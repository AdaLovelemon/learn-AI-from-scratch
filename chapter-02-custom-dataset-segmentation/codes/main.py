import argparse
import os
import time
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
	from tqdm.auto import tqdm
except Exception:  # pragma: no cover
	tqdm = None

from dataset.PascalVOC import PascalVOC2012
from models.unet import UNet


def parse_args():
	parser = argparse.ArgumentParser(description='Train UNet on Pascal VOC 2012 segmentation')
	parser.add_argument(
		'--data-root',
		type=str,
		default=r'E:\Dataset\VOCtrainval_11-May-2012\VOCdevkit\VOC2012',
		help='Path to VOC2012 root directory',
	)
	parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
	parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
	parser.add_argument('--num-workers', type=int, default=4, help='Dataloader workers')
	parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
	parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay')
	parser.add_argument('--image-size', type=int, default=512, help='Input image size (square)')
	parser.add_argument('--base-filters', type=int, default=32, help='UNet base channels')
	parser.add_argument('--norm-type', type=str, default='gn', choices=['bn', 'gn'], help='Normalization type in UNet')
	parser.add_argument('--gn-groups', type=int, default=8, help='Group count for GroupNorm')
	parser.add_argument('--save-dir', type=str, default='checkpoints', help='Checkpoint directory')
	parser.add_argument('--amp', action='store_true', help='Enable mixed precision training')
	parser.add_argument('--use-dice', action='store_true', help='Use CE + Dice hybrid loss')
	parser.add_argument('--dice-weight', type=float, default=0.3, help='Dice loss weight when --use-dice is enabled')
	parser.add_argument('--no-class-weighting', action='store_true', help='Disable automatic class weighting for CE loss')
	parser.add_argument('--class-weight-samples', type=int, default=1024, help='Max mask samples used to estimate class weights')
	parser.add_argument('--disable-tqdm', action='store_true', help='Disable tqdm progress bars')
	return parser.parse_args()


def estimate_class_weights(dataset, num_classes=21, ignore_index=255, max_samples=1024):
	"""Estimate CE class weights from segmentation masks to reduce background dominance."""
	mask_paths = [dataset.annotation_dict[img_id] for img_id in dataset.image_ids if img_id in dataset.annotation_dict]
	if not mask_paths:
		return None

	if max_samples is not None and max_samples > 0:
		mask_paths = mask_paths[: min(len(mask_paths), max_samples)]

	counts = np.zeros(num_classes, dtype=np.float64)
	for p in mask_paths:
		mask = np.array(Image.open(p).convert('P'), dtype=np.uint8)
		valid = mask != ignore_index
		if not np.any(valid):
			continue
		cls = mask[valid]
		counts += np.bincount(cls, minlength=num_classes).astype(np.float64)

	if counts.sum() <= 0:
		return None

	freq = counts / counts.sum()
	weights = 1.0 / np.log(1.02 + freq)
	weights = weights / weights.mean()
	return torch.tensor(weights, dtype=torch.float32)


def compute_confusion_matrix(logits, target, num_classes=21, ignore_index=255):
	pred = torch.argmax(logits, dim=1)
	valid = target != ignore_index
	pred = pred[valid]
	target = target[valid]

	if target.numel() == 0:
		return torch.zeros((num_classes, num_classes), dtype=torch.float64, device=logits.device)

	indices = target * num_classes + pred
	hist = torch.bincount(indices, minlength=num_classes * num_classes)
	return hist.reshape(num_classes, num_classes).to(torch.float64)


def compute_miou_from_confusion(confusion):
	tp = confusion.diag()
	den = confusion.sum(dim=1) + confusion.sum(dim=0) - tp
	valid = den > 0
	if valid.sum() == 0:
		return 0.0
	iou = tp[valid] / (den[valid] + 1e-8)
	return iou.mean().item()


def dice_loss_from_logits(logits, targets, num_classes=21, ignore_index=255, eps=1e-6):
	probs = torch.softmax(logits, dim=1)
	valid = targets != ignore_index
	safe_targets = targets.clone()
	safe_targets[~valid] = 0
	one_hot = torch.nn.functional.one_hot(safe_targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

	valid = valid.unsqueeze(1)
	probs = probs * valid
	one_hot = one_hot * valid

	intersection = (probs * one_hot).sum(dim=(0, 2, 3))
	cardinality = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
	dice = (2.0 * intersection + eps) / (cardinality + eps)

	present = one_hot.sum(dim=(0, 2, 3)) > 0
	if present.any():
		return 1.0 - dice[present].mean()
	return 1.0 - dice.mean()


def build_loss(logits, targets, criterion, num_classes, ignore_index, use_dice, dice_weight):
	ce = criterion(logits, targets)
	if not use_dice:
		return ce
	dice = dice_loss_from_logits(logits, targets, num_classes=num_classes, ignore_index=ignore_index)
	return ce + dice_weight * dice


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, use_amp, num_classes=21, ignore_index=255, use_dice=False, dice_weight=0.3, epoch=None, total_epochs=None, show_progress=True):
	model.train()
	epoch_loss = 0.0
	num_batches = max(len(loader), 1)

	if show_progress and tqdm is not None:
		desc = f'Train {epoch}/{total_epochs}' if epoch is not None and total_epochs is not None else 'Train'
		iterator = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True, mininterval=0.2)
	else:
		iterator = loader

	for step, batch in enumerate(iterator, start=1):
		images = batch['image'].to(device, non_blocking=True)
		targets = batch['target'].to(device, non_blocking=True)

		optimizer.zero_grad(set_to_none=True)

		with torch.amp.autocast(device_type=device.type, enabled=use_amp):
			logits = model(images)
			loss = build_loss(
				logits,
				targets,
				criterion,
				num_classes=num_classes,
				ignore_index=ignore_index,
				use_dice=use_dice,
				dice_weight=dice_weight,
			)

		scaler.scale(loss).backward()
		scaler.step(optimizer)
		scaler.update()

		epoch_loss += loss.item()

		if show_progress and tqdm is not None:
			iterator.set_postfix(loss=f'{epoch_loss / step:.4f}')

	return epoch_loss / num_batches


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes=21, ignore_index=255, use_dice=False, dice_weight=0.3, epoch=None, total_epochs=None, show_progress=True):
	model.eval()
	val_loss = 0.0
	confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=device)
	num_batches = max(len(loader), 1)

	if show_progress and tqdm is not None:
		desc = f'Val {epoch}/{total_epochs}' if epoch is not None and total_epochs is not None else 'Val'
		iterator = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True, mininterval=0.2)
	else:
		iterator = loader

	for step, batch in enumerate(iterator, start=1):
		images = batch['image'].to(device, non_blocking=True)
		targets = batch['target'].to(device, non_blocking=True)

		logits = model(images)
		loss = build_loss(
			logits,
			targets,
			criterion,
			num_classes=num_classes,
			ignore_index=ignore_index,
			use_dice=use_dice,
			dice_weight=dice_weight,
		)

		val_loss += loss.item()
		confusion += compute_confusion_matrix(
			logits,
			targets,
			num_classes=num_classes,
			ignore_index=ignore_index,
		)

		if show_progress and tqdm is not None:
			running_miou = compute_miou_from_confusion(confusion)
			iterator.set_postfix(
				loss=f'{val_loss / step:.4f}',
				miou=f'{running_miou:.4f}',
			)

	mean_loss = val_loss / num_batches
	mean_iou = compute_miou_from_confusion(confusion)
	return mean_loss, mean_iou


def main():
	args = parse_args()

	os.makedirs(args.save_dir, exist_ok=True)

	if not os.path.isdir(args.data_root):
		raise FileNotFoundError(f'Dataset root not found: {args.data_root}')

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	use_amp = args.amp and device.type == 'cuda'
	print(f'Using device: {device}, AMP: {use_amp}')

	train_dataset = PascalVOC2012(
		root_dir=args.data_root,
		image_set='train',
		use_segmentation=True,
		image_size=(args.image_size, args.image_size),
		target_type='index',
		ignore_index=255,
	)
	val_dataset = PascalVOC2012(
		root_dir=args.data_root,
		image_set='val',
		use_segmentation=True,
		image_size=(args.image_size, args.image_size),
		target_type='index',
		ignore_index=255,
	)

	train_loader = DataLoader(
		train_dataset,
		batch_size=args.batch_size,
		shuffle=True,
		num_workers=args.num_workers,
		pin_memory=(device.type == 'cuda'),
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=args.batch_size,
		shuffle=False,
		num_workers=args.num_workers,
		pin_memory=(device.type == 'cuda'),
	)

	model = UNet(
		n_classes=len(PascalVOC2012.CLASSES),
		base_filters=args.base_filters,
		norm_type=args.norm_type,
		gn_groups=args.gn_groups,
	).to(device)
	class_weights = None
	if not args.no_class_weighting:
		class_weights = estimate_class_weights(
			train_dataset,
			num_classes=len(PascalVOC2012.CLASSES),
			ignore_index=255,
			max_samples=args.class_weight_samples,
		)
		if class_weights is not None:
			print(
				f'Using class weighting (samples={min(args.class_weight_samples, len(train_dataset))}): '
				f'bg={class_weights[0].item():.3f}, fg_mean={class_weights[1:].mean().item():.3f}'
			)

	criterion = nn.CrossEntropyLoss(
		weight=(class_weights.to(device) if class_weights is not None else None),
		ignore_index=255,
	)
	optimizer = torch.optim.AdamW(
		model.parameters(),
		lr=args.lr,
		weight_decay=args.weight_decay,
	)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
	scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

	best_iou = -1.0
	for epoch in range(1, args.epochs + 1):
		start = time.time()
		train_loss = train_one_epoch(
			model,
			train_loader,
			optimizer,
			criterion,
			device,
			scaler,
			use_amp,
			num_classes=len(PascalVOC2012.CLASSES),
			ignore_index=255,
			use_dice=args.use_dice,
			dice_weight=args.dice_weight,
			epoch=epoch,
			total_epochs=args.epochs,
			show_progress=not args.disable_tqdm,
		)
		val_loss, val_miou = validate(
			model,
			val_loader,
			criterion,
			device,
			num_classes=len(PascalVOC2012.CLASSES),
			ignore_index=255,
			use_dice=args.use_dice,
			dice_weight=args.dice_weight,
			epoch=epoch,
			total_epochs=args.epochs,
			show_progress=not args.disable_tqdm,
		)
		scheduler.step()

		epoch_time = time.time() - start
		lr = optimizer.param_groups[0]['lr']
		print(
			f'Epoch [{epoch}/{args.epochs}] '
			f'lr={lr:.6f} '
			f'train_loss={train_loss:.4f} '
			f'val_loss={val_loss:.4f} '
			f'val_mIoU={val_miou:.4f} '
			f'time={epoch_time:.1f}s'
		)

		latest_path = os.path.join(args.save_dir, 'unet_voc_latest.pt')
		torch.save(
			{
				'epoch': epoch,
				'model_state_dict': model.state_dict(),
				'optimizer_state_dict': optimizer.state_dict(),
				'val_miou': val_miou,
				'args': vars(args),
			},
			latest_path,
		)

		if val_miou > best_iou:
			best_iou = val_miou
			best_path = os.path.join(args.save_dir, 'unet_voc_best.pt')
			torch.save(
				{
					'epoch': epoch,
					'model_state_dict': model.state_dict(),
					'optimizer_state_dict': optimizer.state_dict(),
					'val_miou': val_miou,
					'args': vars(args),
				},
				best_path,
			)
			print(f'Saved new best checkpoint: {best_path} (mIoU={best_iou:.4f})')

	print(f'Training complete. Best val mIoU: {best_iou:.4f}')


if __name__ == '__main__':
	main()
