import torch
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import os
import sys
import numpy as np
import pandas as pd

# --- SỬA IMPORT ---
# Import đúng model và dataset
from models.hmt_unet.hmt_unet import HMTUNet 
from datasets.dataset import NewFolderDataset 
from configs.config_setting_hmtunet import setting_config 

from engine import * 
from utils import *

import warnings
warnings.filterwarnings("ignore")

def main(config):
    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_dataset = NewFolderDataset(config.data_path, config, train=True)
    
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    
    # --- SỬA: Chỉ load 1 bộ validation dataset ---
    val_dataset = NewFolderDataset(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True, 
                            num_workers=config.num_workers,
                            drop_last=False)

    print('#----------Preparing Model----------#')
    model_cfg = config.model_config
    
    # --- SỬA: Khởi tạo HMTUNet ---
    if config.network == 'hmtunet':
        model = HMTUNet(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            num_heads=model_cfg['num_heads'],       # Thêm tham số này từ config
            window_size=model_cfg['window_size'],   # Thêm tham số này từ config
            dim=model_cfg['dim'],
            in_dim=model_cfg['in_dim'],
            mlp_ratio=model_cfg['mlp_ratio'],
            resolution=model_cfg['resolution'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
            use_moe_encoder=model_cfg.get('use_moe_encoder', False),
            use_moe_decoder=model_cfg.get('use_moe_decoder', False),
            moe_experts=model_cfg.get('moe_experts', 4),
            moe_topk=model_cfg.get('moe_topk', 2)
        )
        # model.load_from() # Đã được gọi trong __init__ của HMTUNet rồi
        
    else: 
        raise Exception(f'Network {config.network} is not defined!')
    
    model = model.cuda()

    # Tính toán params và FLOPs (nếu utils hỗ trợ)
    try:
        cal_params_flops(model, 224, logger)
    except:
        print("Skipping FLOPs calculation due to compatibility issues.")

    print('#----------Preparing loss, opt, sch----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    max_dice = -1
    start_epoch = 1
    max_epoch = 1

    if os.path.exists(resume_model):
        print('#----------Resume Model----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        max_dice, max_epoch, dice = checkpoint.get('max_dice', -1), checkpoint.get('max_epoch', 1), checkpoint.get('dice', 0)
        logger.info(f'Resuming from epoch: {saved_epoch}, max_dice: {max_dice:.4f}')

    step = 0
    metrics_history = []
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        # Gọi hàm train_one_epoch từ engine.py
        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )

        # --- SỬA: Validation loop đơn giản hơn ---
        # Gọi hàm val_one_epoch từ engine.py
        metrics = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config,
                val_data_name='MyDataset'
            )

        # Lấy learning rate hiện tại
        now_lr = optimizer.state_dict()['param_groups'][0]['lr']

        # Lưu metrics vào lịch sử
        row = {'epoch': epoch, 'lr': now_lr}
        row.update(metrics)
        metrics_history.append(row)

        # Lưu best model theo dice
        dice = metrics.get('dice', 0)
        if dice > max_dice:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            max_dice = dice
            max_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'max_dice': max_dice,
                'max_epoch': max_epoch,
                'dice': dice,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))

        # Ghi lịch sử metrics ra file Excel (ghi đè mỗi epoch)
        try:
            df = pd.DataFrame(metrics_history)
            df.to_excel(os.path.join(config.work_dir, 'training_metrics.xlsx'), index=False)
        except Exception as e:
            logger.warning(f'Failed to write metrics Excel: {e}')

    # Testing sau khi train xong
    # if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
    #     print('#----------Testing Best Model----------#')
    #     best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'), map_location=torch.device('cpu'))
    #     model.load_state_dict(best_weight)
        
    #     test_one_epoch(
    #         val_loader,
    #         model,
    #         criterion,
    #         logger,
    #         config,
    #         test_data_name='MyDataset_Test'
    #     )
        
    #     os.rename(
    #         os.path.join(checkpoint_dir, 'best.pth'),
    #         os.path.join(checkpoint_dir, f'best-epoch{max_epoch}-dice{max_dice:.4f}.pth')
    #     )      

if __name__ == '__main__':
    # Load config từ file hmtunet
    config = setting_config
    main(config)