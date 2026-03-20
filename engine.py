import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast as autocast
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score, accuracy_score, confusion_matrix
from utils import save_imgs


def train_one_epoch(train_loader,
                    model,
                    criterion, 
                    optimizer, 
                    scheduler,
                    epoch, 
                    step,
                    logger, 
                    config,
                    writer):
    '''
    train model for one epoch
    '''
    # switch to train mode
    model.train() 
 
    loss_list = []

    for iter, data in enumerate(train_loader):
        step += iter
        optimizer.zero_grad()
        images, targets = data
        images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()

        targets = targets.long()
        
        # Nếu target có shape (Batch, H, W, 1) hoặc (Batch, 1, H, W) thì cần squeeze để thành (Batch, H, W)
        # CrossEntropyLoss yêu cầu target là (Batch, H, W)
        if targets.ndim == 4:
            targets = targets.squeeze()

        out = model(images)
        loss = criterion(out, targets)

        loss.backward()
        optimizer.step()
        
        loss_list.append(loss.item())

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']

        writer.add_scalar('loss', loss, global_step=step)

        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
    scheduler.step() 
    return step


def val_one_epoch(test_loader,
                    model,
                    criterion, 
                    epoch, 
                    logger,
                    config,
                    val_data_name=None):
    # switch to evaluate mode
    model.eval()
    y_trues = []
    y_preds = []
    loss_list = []
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).long()

            # Ensure target shape (B, H, W)
            if msk.ndim == 4:
                msk = msk.squeeze(1)

            out = model(img)
            if type(out) is tuple:
                out = out[0]

            # loss expects (B, C, H, W) and target (B, H, W)
            loss = criterion(out, msk)
            loss_list.append(loss.item())

            # Get predictions
            if out.dim() == 4:
                preds = torch.argmax(out, dim=1)
            else:
                preds = (out > config.threshold).long()

            y_preds.append(preds.cpu().numpy().ravel())
            y_trues.append(msk.cpu().numpy().ravel())

    # concatenate
    if len(y_preds) > 0:
        y_pred = np.concatenate(y_preds)
        y_true = np.concatenate(y_trues)
    else:
        y_pred = np.array([])
        y_true = np.array([])

    metrics = {
        'loss': float(np.mean(loss_list)) if len(loss_list) > 0 else 0.0,
        'dice': 0.0,
        'iou': 0.0,
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0
    }

    if y_true.size > 0:
        # Use macro average to treat classes equally
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        iou = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        metrics.update({
            'dice': float(f1),
            'iou': float(iou),
            'accuracy': float(acc),
            'precision': float(precision),
            'recall': float(recall)
        })

    if val_data_name is not None:
        log_info = f'val_datasets_name: {val_data_name}'
        print(log_info)
        logger.info(log_info)

    log_info = f' val epoch: {epoch}, loss: {metrics["loss"]:.4f}, iou: {metrics["iou"]:.4f}, dice: {metrics["dice"]:.4f}, accuracy: {metrics["accuracy"]:.4f}, precision: {metrics["precision"]:.4f}, recall: {metrics["recall"]:.4f}'
    print(log_info)
    logger.info(log_info)

    return metrics


def test_one_epoch(test_loader,
                    model,
                    criterion,
                    logger,
                    config,
                    test_data_name=None):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            msk = msk.long()
        
            # Nếu target có shape (Batch, H, W, 1) hoặc (Batch, 1, H, W) thì cần squeeze để thành (Batch, H, W)
            # CrossEntropyLoss yêu cầu target là (Batch, H, W)
            if msk.ndim == 4:
                msk = msk.squeeze()

            out = model(img)
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            msk = msk.squeeze(1).cpu().detach().numpy()
            gts.append(msk)
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 
            if i % config.save_interval == 0:
                save_imgs(img, msk, out, i, config.work_dir + 'outputs/', config.datasets, config.threshold, test_data_name=test_data_name)

        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        if test_data_name is not None:
            log_info = f'test_datasets_name: {test_data_name}'
            print(log_info)
            logger.info(log_info)
        log_info = f'test of best model, loss: {np.mean(loss_list):.4f},miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    return np.mean(loss_list)