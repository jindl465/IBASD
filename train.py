import time, os, torch, argparse, warnings, glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import wandb  # wandb
from sklearn.manifold import TSNE
import random

from dataLoader import train_loader, val_loader
from utils.tools import *
from ASD import ASD

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import seaborn as sns

# Patch masking class
class RandomPatchMasking:
    """Random patch masking augmentation for visual features"""
    def __init__(self, 
                 mask_prob=0.3,           
                 num_patches_range=(1, 4), 
                 patch_size_range=(0.1, 0.3), 
                 mask_value=0.0):         
        self.mask_prob = mask_prob
        self.num_patches_range = num_patches_range
        self.patch_size_range = patch_size_range
        self.mask_value = mask_value
    
    def __call__(self, visual_feature):
        if random.random() > self.mask_prob:
            return visual_feature
        
        # Handle both batched and single sample inputs
        if visual_feature.dim() == 3:
            visual_feature = visual_feature.unsqueeze(0)
            single_sample = True
        else:
            single_sample = False
        
        batch_size, channels, height, width = visual_feature.shape
        masked_feature = visual_feature.clone()
        
        for b in range(batch_size):
            num_patches = random.randint(*self.num_patches_range)
            
            for _ in range(num_patches):
                patch_size_h = random.uniform(*self.patch_size_range)
                patch_size_w = random.uniform(*self.patch_size_range)
                
                patch_h = int(height * patch_size_h)
                patch_w = int(width * patch_size_w)
                
                start_h = random.randint(0, max(0, height - patch_h))
                start_w = random.randint(0, max(0, width - patch_w))
                
                masked_feature[b, :, start_h:start_h+patch_h, start_w:start_w+patch_w] = self.mask_value
        
        if single_sample:
            masked_feature = masked_feature.squeeze(0)
        
        return masked_feature

def parse_range_arg(range_str):
    """Parse range argument from string like '1,4' to tuple (1, 4)"""
    try:
        values = range_str.split(',')
        if len(values) == 2:
            return (float(values[0]), float(values[1]))
        else:
            raise ValueError("Range should have exactly 2 values")
    except:
        raise ValueError(f"Invalid range format: {range_str}")

def main():
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description = "Model Training")
    # Training details
    parser.add_argument('--lr',           type=float, default=0.001, help='Learning rate')
    parser.add_argument('--lrDecay',      type=float, default=0.95,  help='Learning rate decay rate')
    parser.add_argument('--maxEpoch',     type=int,   default=30,    help='Maximum number of epochs')
    parser.add_argument('--testInterval', type=int,   default=1,     help='Test and save every [testInterval] epochs')
    parser.add_argument('--batchSize',    type=int,   default=2000,  help='Dynamic batch size, default is 2000 frames')
    parser.add_argument('--nDataLoaderThread', type=int, default=4,  help='Number of loader threads')
    # Data path
    parser.add_argument('--dataPathAVA',  type=str, default="AVADataPath", help='Save path of AVA dataset')
    parser.add_argument('--savePath',     type=str, default="exps/exp1", help='Directory for checkpoints, scores and evaluation outputs')
    # Data selection
    parser.add_argument('--evalDataType', type=str, default="val", help='Only for AVA, to choose the dataset for evaluation, val or test')
    # Disentangle
    parser.add_argument('--disentWeight', type=float, default=0.01, help='Weight for disentanglement loss')
    parser.add_argument('--beta',         type=float, default=1.0, help='Weight for irrelevant-audio MI loss')
    parser.add_argument('--gamma',        type=float, default=0.1, help='Weight for relevant-irrelevant MI loss')
    parser.add_argument('--visualize_disentangle', dest='visualize_disentangle', action='store_true', help='Visualize disentangled features')
    # wandb
    parser.add_argument('--use_wandb',    dest='use_wandb', action='store_true', help='Use wandb for logging')
    parser.add_argument('--wandb_project', type=str, default="Disentangle-ASD", help='Wandb project name')
    parser.add_argument('--wandb_name',    type=str, default="", help='Wandb run name (default: auto-generated)')
    # Patch masking
    parser.add_argument('--use_patch_masking', dest='use_patch_masking', action='store_true', 
                       help='Use random patch masking for robust training')
    parser.add_argument('--mask_prob', type=float, default=0.3, 
                       help='Probability of applying patch masking (default: 0.3)')
    parser.add_argument('--num_patches_range', type=str, default='1,4', 
                       help='Range of number of patches to mask (default: "1,4")')
    parser.add_argument('--patch_size_range', type=str, default='0.1,0.3', 
                       help='Range of patch size as fraction of image (default: "0.1,0.3")')
    parser.add_argument('--mask_value', type=float, default=0.0, 
                       help='Value to fill masked patches with (default: 0.0)')
    parser.add_argument('--visualize_masking', dest='visualize_masking', action='store_true', 
                       help='Save visualization of patch masking during training')
    # For download dataset only, for evaluation only
    parser.add_argument('--downloadAVA',     dest='downloadAVA', action='store_true', help='Only download AVA dataset and do related preprocess')
    parser.add_argument('--evaluation',      dest='evaluation', action='store_true', help='Only do evaluation by using pretrained model [pretrain_AVA.model]')
    
    args = parser.parse_args()
    
    # Parse range arguments
    if hasattr(args, 'num_patches_range') and args.num_patches_range:
        args.num_patches_range = parse_range_arg(args.num_patches_range)
        # Convert to int for num_patches_range
        args.num_patches_range = (int(args.num_patches_range[0]), int(args.num_patches_range[1]))
    if hasattr(args, 'patch_size_range') and args.patch_size_range:
        args.patch_size_range = parse_range_arg(args.patch_size_range)
    
    # Data loader
    args = init_args(args)

    # Initialize patch masking if enabled
    patch_masker = None
    if args.use_patch_masking:
        patch_masker = RandomPatchMasking(
            mask_prob=args.mask_prob,
            num_patches_range=args.num_patches_range,
            patch_size_range=args.patch_size_range,
            mask_value=args.mask_value
        )
        print(f"Patch masking enabled: prob={args.mask_prob}, "
              f"patches={args.num_patches_range}, size={args.patch_size_range}")

    # wandb initialization
    if args.use_wandb:
        run_name = args.wandb_name if args.wandb_name else f"disent-w{args.disentWeight}-b{args.beta}-g{args.gamma}"
        if args.use_patch_masking:
            run_name += f"-patch{args.mask_prob}"
        
        config = vars(args)
        # Add patch masking config to wandb
        if args.use_patch_masking:
            config.update({
                "patch_masking_enabled": True,
                "patch_mask_prob": args.mask_prob,
                "patch_num_patches_range": args.num_patches_range,
                "patch_size_range": args.patch_size_range,
                "patch_mask_value": args.mask_value
            })
        
        wandb.init(project=args.wandb_project, name=run_name, config=config)

    if args.downloadAVA == True:
        preprocess_AVA(args)
        quit()

    # Wrapper to apply patch masking to visual input during training
    class PatchMaskingWrapper:
        def __init__(self, loader, patch_masker=None):
            self.loader = loader
            self.patch_masker = patch_masker
        
        def __iter__(self):
            for batch in self.loader:
                if self.patch_masker is not None and len(batch) >= 2:
                    audioFeature, visualFeature, *rest = batch
                    # Visual feature patch masking.
                    # The loader yields [1, B, T, H, W]; mask each clip [B, T, H, W] so that
                    # the same spatial patches are hidden across all frames of a clip.
                    if isinstance(visualFeature, torch.Tensor):
                        if visualFeature.dim() == 5:
                            visualFeature = self.patch_masker(visualFeature[0]).unsqueeze(0)
                        else:
                            visualFeature = self.patch_masker(visualFeature)
                    yield (audioFeature, visualFeature, *rest)
                else:
                    yield batch
        
        def __len__(self):
            return len(self.loader)

    loader = train_loader(trialFileName = args.trainTrialAVA, \
                          audioPath      = os.path.join(args.audioPathAVA , 'train'), \
                          visualPath     = os.path.join(args.visualPathAVA, 'train'), \
                          **vars(args))
    base_trainLoader = torch.utils.data.DataLoader(loader, batch_size = 1, shuffle = True, num_workers = args.nDataLoaderThread, pin_memory = True, prefetch_factor = 2)
    
    # Apply PatchMaskingWrapper to training loader
    trainLoader = PatchMaskingWrapper(base_trainLoader, patch_masker)

    loader = val_loader(trialFileName = args.evalTrialAVA, \
                        audioPath     = os.path.join(args.audioPathAVA , args.evalDataType), \
                        visualPath    = os.path.join(args.visualPathAVA, args.evalDataType), \
                        **vars(args))
    valLoader = torch.utils.data.DataLoader(loader, batch_size = 1, shuffle = False, num_workers = 64, pin_memory = True)

    if args.evaluation == True:
        s = ASD(**vars(args))
        s.loadParameters('weight/best.model')
        print("Model %s loaded from previous state!"%('pretrain_AVA.model'))
        mAP, disent_metrics = s.evaluate_network(loader = valLoader, **vars(args))
        print("mAP %2.2f%%, DisentLoss %.4f, MI_rel %.4f, MI_irrel %.4f, MI_rel_irrel %.4f" %(mAP, disent_metrics['disent_loss'], 
                      disent_metrics['mi_relevant_audio'], disent_metrics['mi_irrelevant_audio'], disent_metrics['mi_relevant_irrelevant']))
        
        if args.use_wandb:
            wandb.log({"eval_mAP": mAP})
        
        if args.visualize_disentangle:
            visualize_disentanglement(s, valLoader, args)
        
        quit()

    modelfiles = glob.glob('%s/model_0*.model'%args.modelSavePath)
    modelfiles.sort()  
    if len(modelfiles) >= 1:
        print("Model %s loaded from previous state!"%modelfiles[-1])
        epoch = int(os.path.splitext(os.path.basename(modelfiles[-1]))[0][6:]) + 1
        s = ASD(epoch = epoch, **vars(args))
        s.loadParameters(modelfiles[-1])
    else:
        epoch = 1
        s = ASD(epoch = epoch, **vars(args))

    mAPs = []
    scoreFile = open(args.scoreSavePath, "a+")

    # For tracking disentanglement losses
    disentLosses = []
    miRelevantAudio = []
    miIrrelevantAudio = []
    miRelevantIrrelevant = []

    # Patch masking visualization counter
    masking_vis_counter = 0

    while(1):        
        # Training (returns disentanglement metrics)
        loss, lr, disent_metrics = s.train_network(epoch = epoch, loader = trainLoader, **vars(args))
        
        # Save masking visualization on epoch 1 or every 10 epochs
        if args.use_patch_masking and args.visualize_masking and (epoch == 1 or epoch % 10 == 0):
            save_patch_masking_examples(trainLoader, patch_masker, args, epoch)
        
        # Log training metrics to wandb
        if args.use_wandb:
            wandb_metrics = {
                "epoch": epoch,
                "train_loss": loss,
                "learning_rate": lr
            }
            
            # Extended logging: print disentanglement metrics
            if disent_metrics is not None:
                wandb_metrics.update({
                    "disent_loss": disent_metrics['disent_loss'],
                    "mi_relevant_audio": disent_metrics['mi_relevant_audio'],
                    "mi_irrelevant_audio": disent_metrics['mi_irrelevant_audio'],
                    "mi_relevant_irrelevant": disent_metrics['mi_relevant_irrelevant']
                })
                
                # Optionally visualize disentanglement embeddings
                disentLosses.append(disent_metrics['disent_loss'])
                miRelevantAudio.append(disent_metrics['mi_relevant_audio'])
                miIrrelevantAudio.append(disent_metrics['mi_irrelevant_audio'])
                miRelevantIrrelevant.append(disent_metrics['mi_relevant_irrelevant'])
            
            wandb.log(wandb_metrics)
        
        if epoch % args.testInterval == 0:        
            s.saveParameters(args.modelSavePath + "/model_%04d.model"%epoch)
            mAP, _ = s.evaluate_network(epoch = epoch, loader = valLoader, **vars(args))
            mAPs.append(mAP)
            
            # Log evaluation metrics to wandb
            if args.use_wandb:
                wandb.log({
                    "eval_mAP": mAP,
                    "best_mAP": max(mAPs)
                })
            
            # Extended logging – includes disentanglement metrics
            if disent_metrics is not None:
                patch_info = f", PatchMask: {args.mask_prob}" if args.use_patch_masking else ""
                print(time.strftime("%Y-%m-%d %H:%M:%S"), 
                      "%d epoch, mAP %2.2f%%, bestmAP %2.2f%%, DisentLoss %.4f, MI_rel %.4f, MI_irrel %.4f%s"%(
                      epoch, mAP, max(mAPs), disent_metrics['disent_loss'], 
                      disent_metrics['mi_relevant_audio'], disent_metrics['mi_irrelevant_audio'], patch_info))
                
                scoreFile.write("%d epoch, LR %f, LOSS %f, DisentLoss %.4f, MI_rel %.4f, MI_irrel %.4f, mAP %2.2f%%, bestmAP %2.2f%%\n"%(
                    epoch, lr, loss, disent_metrics['disent_loss'], disent_metrics['mi_relevant_audio'], 
                    disent_metrics['mi_irrelevant_audio'], mAP, max(mAPs)))
            else:
                patch_info = f", PatchMask: {args.mask_prob}" if args.use_patch_masking else ""
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "%d epoch, mAP %2.2f%%, bestmAP %2.2f%%%s"%(epoch, mAP, max(mAPs), patch_info))
                scoreFile.write("%d epoch, LR %f, LOSS %f, mAP %2.2f%%, bestmAP %2.2f%%\n"%(epoch, lr, loss, mAP, max(mAPs)))
            
            scoreFile.flush()
            
            # Save disentanglement visuals periodically to wandb
            if args.visualize_disentangle:
                vis_file = visualize_disentanglement(s, valLoader, args, epoch)
                if args.use_wandb and vis_file:
                    wandb.log({"disentanglement_visualization": wandb.Image(vis_file)})

        if epoch >= args.maxEpoch:        
            # Finalization if training is complete
            if len(disentLosses) > 0:
                metrics_plot = plot_disentanglement_metrics(disentLosses, miRelevantAudio, miIrrelevantAudio, miRelevantIrrelevant, args)
                if args.use_wandb and metrics_plot:
                    wandb.log({"disentanglement_metrics_summary": wandb.Image(metrics_plot)})
            if args.use_wandb:
                wandb.finish()
            quit()

        epoch += 1

def save_patch_masking_examples(trainLoader, patch_masker, args, epoch):
    print(f"Saving patch masking examples for epoch {epoch}...")
    
    # Visualization save path
    vis_dir = os.path.join(args.savePath, 'patch_masking_vis')
    os.makedirs(vis_dir, exist_ok=True)
    

    sample_count = 0
    max_samples = 8 
    
    original_features = []
    masked_features = []
    

    for batch_idx, (audioFeature, visualFeature, labels) in enumerate(trainLoader.loader):
        if sample_count >= max_samples:
            break
        
        # 원본 visual feature 저장
        original_features.append(visualFeature[0][:4]) 
        
        # apply masking
        masked_visual = patch_masker(visualFeature[0][:4])
        masked_features.append(masked_visual)
        
        sample_count += visualFeature[0].size(0)
        
        if batch_idx >= max_samples // 4:  # 2-3 batch
            break
    
    # visualization
    if original_features and masked_features:
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        fig.suptitle(f'Patch Masking Examples - Epoch {epoch}', fontsize=16)
        
        for i in range(min(4, len(original_features))):
            if i < len(original_features):
                orig_sample = original_features[i][0] 
                mask_sample = masked_features[i][0]
                
                
                if orig_sample.dim() == 3:  # (C, H, W)
                    if orig_sample.size(0) == 3:  # RGB
                        orig_img = orig_sample.permute(1, 2, 0).cpu().numpy()
                        mask_img = mask_sample.permute(1, 2, 0).cpu().numpy()
                    else:  
                        orig_img = orig_sample[0].cpu().numpy()  
                        mask_img = mask_sample[0].cpu().numpy()
                        axes[i, 0].imshow(orig_img, cmap='gray')
                        axes[i, 2].imshow(mask_img, cmap='gray')
                else:
                    orig_img = orig_sample.cpu().numpy()
                    mask_img = mask_sample.cpu().numpy()
                    axes[i, 0].imshow(orig_img, cmap='gray')
                    axes[i, 2].imshow(mask_img, cmap='gray')
                
                # Normalization
                if orig_sample.size(0) == 3: 
                    if orig_img.max() > 1.0 or orig_img.min() < 0.0:
                        orig_img = np.clip((orig_img - orig_img.min()) / (orig_img.max() - orig_img.min()), 0, 1)
                        mask_img = np.clip((mask_img - mask_img.min()) / (mask_img.max() - mask_img.min()), 0, 1)
                    
                    axes[i, 0].imshow(orig_img)
                    axes[i, 2].imshow(mask_img)
                
                axes[i, 0].set_title(f'Original {i+1}')
                axes[i, 0].axis('off')
                
                axes[i, 2].set_title(f'Masked {i+1}')
                axes[i, 2].axis('off')
                
                if orig_sample.size(0) == 3:
                    diff_img = np.abs(orig_img - mask_img)
                    axes[i, 1].imshow(diff_img)
                else:
                    diff_img = np.abs(orig_img - mask_img)
                    axes[i, 1].imshow(diff_img, cmap='hot')
                
                axes[i, 1].set_title(f'Difference {i+1}')
                axes[i, 1].axis('off')
                
                mask_binary = (orig_sample == args.mask_value).float()
                if mask_binary.dim() == 3 and mask_binary.size(0) > 1:
                    mask_binary = mask_binary[0]
                axes[i, 3].imshow(mask_binary.cpu().numpy(), cmap='Reds', alpha=0.7)
                axes[i, 3].set_title(f'Mask Regions {i+1}')
                axes[i, 3].axis('off')
        
        for i in range(len(original_features), 4):
            for j in range(4):
                axes[i, j].axis('off')
        
        plt.tight_layout()
        
        save_path = os.path.join(vis_dir, f'patch_masking_epoch_{epoch:04d}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Patch masking visualization saved to {save_path}")
        
        if args.use_wandb:
            wandb.log({f"patch_masking_examples_epoch_{epoch}": wandb.Image(save_path)})
        
        return save_path
    
    return None

def visualize_disentanglement(model, loader, args, epoch=None):
    print("Visualizing enhanced disentangled features...")
    
    vis_dir = os.path.join(args.savePath, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    model.eval()
    z_relevant_all = []
    z_irrelevant_all = []
    speaking_labels = []
    
    max_samples = 500
    sample_count = 0
    
    with torch.no_grad():
        for idx, (audioFeature, visualFeature, labels) in enumerate(loader):
            if sample_count >= max_samples:
                break
                
            audioFeature = audioFeature[0].cuda()
            visualFeature = visualFeature[0].cuda()
            labels = labels[0].reshape((-1)).cuda()
            
            audio_embed = model.model.forward_audio_frontend(audioFeature)
            _, visual_embed_rel, visual_embed_irrel = model.model.forward_visual_frontend(visualFeature)
            
            if len(visual_embed_rel.shape) > 2:
                visual_embed_rel = visual_embed_rel.mean(dim=1) 
                visual_embed_irrel = visual_embed_irrel.mean(dim=1)
            elif len(visual_embed_rel.shape) == 2 and visual_embed_rel.shape[0] > 1:
                visual_embed_rel = visual_embed_rel.mean(dim=0, keepdim=True)
                visual_embed_irrel = visual_embed_irrel.mean(dim=0, keepdim=True)
            
            z_relevant_all.append(visual_embed_rel.cpu().numpy())
            z_irrelevant_all.append(visual_embed_irrel.cpu().numpy())
            
            if len(labels.shape) > 1 or labels.size(0) > 1:
                avg_label = labels.float().mean().item()
                binary_label = 1 if avg_label > 0.5 else 0
                speaking_labels.append(binary_label)
            else:
                speaking_labels.append(labels.cpu().numpy())
            
            sample_count += 1 
    
    try:
        z_relevant_all = np.vstack(z_relevant_all)
        z_irrelevant_all = np.vstack(z_irrelevant_all)
        speaking_labels = np.array(speaking_labels)
    except ValueError as e:
        print(f"Shape mismatch error: {e}")
        print("Trying alternative approach...")

        z_relevant_flattened = []
        z_irrelevant_flattened = []
        
        for rel, irrel in zip(z_relevant_all, z_irrelevant_all):
            z_relevant_flattened.append(rel.flatten())
            z_irrelevant_flattened.append(irrel.flatten())
        
        min_len_rel = min(len(x) for x in z_relevant_flattened)
        min_len_irrel = min(len(x) for x in z_irrelevant_flattened)
        
        z_relevant_all = np.array([x[:min_len_rel] for x in z_relevant_flattened])
        z_irrelevant_all = np.array([x[:min_len_irrel] for x in z_irrelevant_flattened])
        speaking_labels = np.array(speaking_labels)
    
    n_samples = min(max_samples, len(speaking_labels))
    z_relevant_all = z_relevant_all[:n_samples]
    z_irrelevant_all = z_irrelevant_all[:n_samples]
    speaking_labels = speaking_labels[:n_samples]
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    z_relevant_2d = tsne.fit_transform(z_relevant_all)
    z_irrelevant_2d = tsne.fit_transform(z_irrelevant_all)
    
    create_cluster_center_visualization(z_relevant_2d, z_irrelevant_2d, speaking_labels, 
                                      vis_dir, epoch, "clusters")

# Cluster center comparison visualization
def create_cluster_center_visualization(z_rel_2d, z_irrel_2d, labels, vis_dir, epoch, suffix):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    rel_speaking_center = np.mean(z_rel_2d[labels == 1], axis=0)
    rel_not_speaking_center = np.mean(z_rel_2d[labels == 0], axis=0)
    irrel_speaking_center = np.mean(z_irrel_2d[labels == 1], axis=0)
    irrel_not_speaking_center = np.mean(z_irrel_2d[labels == 0], axis=0)
    
    rel_distance = np.linalg.norm(rel_speaking_center - rel_not_speaking_center)
    irrel_distance = np.linalg.norm(irrel_speaking_center - irrel_not_speaking_center)
    
    # Speech-Relevant
    ax1.scatter(z_rel_2d[labels == 1, 0], z_rel_2d[labels == 1, 1], 
               c='red', alpha=0.5, s=20, label='Speaking')
    ax1.scatter(z_rel_2d[labels == 0, 0], z_rel_2d[labels == 0, 1], 
               c='blue', alpha=0.5, s=20, label='Not Speaking')
    
    ax1.scatter(rel_speaking_center[0], rel_speaking_center[1], 
               c='darkred', s=200, marker='x', linewidth=5, label='Speaking Center')
    ax1.scatter(rel_not_speaking_center[0], rel_not_speaking_center[1], 
               c='darkblue', s=200, marker='x', linewidth=5, label='Not Speaking Center')
    
    ax1.plot([rel_speaking_center[0], rel_not_speaking_center[0]], 
             [rel_speaking_center[1], rel_not_speaking_center[1]], 
             'k--', linewidth=2, alpha=0.7)
    
    ax1.grid(True, alpha=0.3)
    
    # Speech-Irrelevant
    ax2.scatter(z_irrel_2d[labels == 1, 0], z_irrel_2d[labels == 1, 1], 
               c='red', alpha=0.5, s=20, label='Speaking')
    ax2.scatter(z_irrel_2d[labels == 0, 0], z_irrel_2d[labels == 0, 1], 
               c='blue', alpha=0.5, s=20, label='Not Speaking')
    
    ax2.scatter(irrel_speaking_center[0], irrel_speaking_center[1], 
               c='darkred', s=200, marker='x', linewidth=5, label='Speaking Center')
    ax2.scatter(irrel_not_speaking_center[0], irrel_not_speaking_center[1], 
               c='darkblue', s=200, marker='x', linewidth=5, label='Not Speaking Center')
    
    ax2.plot([irrel_speaking_center[0], irrel_not_speaking_center[0]], 
             [irrel_speaking_center[1], irrel_not_speaking_center[1]], 
             'k--', linewidth=2, alpha=0.7)
    
    ax2.grid(True, alpha=0.3)
    
    filename = f'disentangled_{suffix}_epoch_{epoch}.png' if epoch else f'disentangled_{suffix}.png'
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Enhanced disentanglement visualizations saved to {vis_dir}")
    print(f"Speech-Relevant cluster distance: {rel_distance:.3f}")
    print(f"Speech-Irrelevant cluster distance: {irrel_distance:.3f}")
    print(f"Disentanglement ratio (rel/irrel): {rel_distance/irrel_distance:.3f}")

# save disentangle metric
def plot_disentanglement_metrics(disentLosses, miRelevantAudio, miIrrelevantAudio, miRelevantIrrelevant, args):
    vis_dir = os.path.join(args.savePath, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(disentLosses)
    plt.title('Disentanglement Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(miRelevantAudio)
    plt.title('MI(Relevant Features, Audio)')
    plt.xlabel('Epoch')
    plt.ylabel('Mutual Information')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 3)
    plt.plot(miIrrelevantAudio)
    plt.title('MI(Irrelevant Features, Audio)')
    plt.xlabel('Epoch')
    plt.ylabel('Mutual Information')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(miRelevantIrrelevant)
    plt.title('MI(Relevant Features, Irrelevant Features)')
    plt.xlabel('Epoch')
    plt.ylabel('Mutual Information')
    plt.grid(True, alpha=0.3)
    
    # Patch masking 
    if args.use_patch_masking:
        plt.suptitle(f'Disentanglement Metrics (with Patch Masking: {args.mask_prob})', fontsize=16)
    else:
        plt.suptitle('Disentanglement Metrics', fontsize=16)
    
    save_path = os.path.join(vis_dir, 'disentanglement_metrics.png')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Disentanglement metrics plot saved to {save_path}")
    return save_path

if __name__ == '__main__':
    main()