import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, time, numpy, os, subprocess, pandas, tqdm
from subprocess import PIPE

from loss import lossAV, lossV, DisentanglementLoss
from model.Model import ASD_Model
from utils.occlude_lips import occlude_lips_with_landmark

class ASD(nn.Module):
    def __init__(self, lr=0.001, lrDecay=0.95, **kwargs):
        super(ASD, self).__init__()
        self.model = ASD_Model().cuda()
        self.lossAV = lossAV().cuda()
        self.lossV = lossV().cuda()
        self.disentanglement_loss = DisentanglementLoss(
            beta=kwargs.get('beta', 1.0), gamma=kwargs.get('gamma', 0.1)).cuda()
        self.optim = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optim, step_size=1, gamma=lrDecay)
        print(time.strftime("%m-%d %H:%M:%S") + " Model parameter count = %.2f M" %
              (sum(param.numel() for param in self.model.parameters()) / 1e6))

    def train_network(self, loader, epoch, **kwargs):
        self.train()
        self.scheduler.step(epoch - 1)  # StepLR scheduler step

        # Initialize all metrics
        index, top1, lossV, lossAV, loss = 0, 0, 0, 0, 0

        # Initialize disentanglement-related metrics
        loss_disent, mi_rel, mi_irrel, mi_rel_irrel, mi_irrel_img = 0, 0, 0, 0, 0

        lr = self.optim.param_groups[0]['lr']
        r = 1.3 - 0.02 * (epoch - 1)

        for num, (audioFeature, visualFeature, labels) in enumerate(loader, start=1):
            self.zero_grad()

            audioEmbed = self.model.forward_audio_frontend(audioFeature[0].cuda())
            visualEmbed_full, visualEmbed_rel, visualEmbed_irrel = self.model.forward_visual_frontend(visualFeature[0].cuda())

            outsAV = self.model.forward_audio_visual_backend(audioEmbed, (visualEmbed_full, visualEmbed_rel, visualEmbed_irrel))
            outsV = self.model.forward_visual_backend((visualEmbed_full, visualEmbed_rel, visualEmbed_irrel))

            labels = labels[0].reshape((-1)).cuda()

            # AV and Visual losses
            nlossAV, _, _, prec = self.lossAV.forward(outsAV, labels, r)
            nlossV = self.lossV.forward(outsV, labels)

            # Compute disentanglement loss
            ndisent, nmi_rel, nmi_irrel, nmi_rel_irre = self.disentanglement_loss(
                visualEmbed_rel, visualEmbed_irrel, audioEmbed)

            # Total loss (including disentanglement)
            disentWeight = kwargs.get('disentWeight', 0.01)
            nloss = nlossAV + 0.5 * nlossV + disentWeight * ndisent

            # Accumulate losses and metrics
            lossV += nlossV.detach().cpu().numpy()
            lossAV += nlossAV.detach().cpu().numpy()
            loss += nloss.detach().cpu().numpy()

            loss_disent += ndisent.detach().cpu().numpy()
            mi_rel += nmi_rel.detach().cpu().numpy()
            mi_irrel += nmi_irrel.detach().cpu().numpy()
            mi_rel_irrel += nmi_rel_irre.detach().cpu().numpy()

            top1 += prec
            nloss.backward()
            self.optim.step()
            index += len(labels)

            sys.stderr.write(time.strftime("%m-%d %H:%M:%S") +
                             " [%2d] Lr: %5f, Tr: %.2f%%, " % (epoch, lr, 100 * (num / len(loader))) +
                             " L_V: %.5f, L_AV: %.5f, D_L: %.5f, Loss: %.5f, ACC: %2.2f%% \r"
                             % (lossV / num, lossAV / num, loss_disent / num, loss / num, 100 * (top1 / index)))
            sys.stderr.flush()

        sys.stdout.write("\n")

        # Return disentanglement metrics
        disent_metrics = {
            'disent_loss': loss_disent / num,
            'mi_relevant_audio': mi_rel / num,
            'mi_irrelevant_audio': mi_irrel / num,
            'mi_relevant_irrelevant': mi_rel_irrel / num,
        }

        return loss / num, lr, disent_metrics

    def evaluate_network(self, loader, evalCsvSave, evalOrig, **kwargs):
        self.eval()
        predScores = []

        # Initialize disentanglement metrics
        loss_disent, mi_rel, mi_irrel, mi_rel_irrel, mi_irrel_img = 0, 0, 0, 0, 0
        num = 0

        for audioFeature, visualFeature, labels in tqdm.tqdm(loader):
            with torch.no_grad():
                audioEmbed = self.model.forward_audio_frontend(audioFeature[0].cuda())
                # Optionally apply lip occlusion
                # visualMasked = occlude_lips_with_landmark(visualFeature[0])
                visualEmbed_full, visualEmbed_rel, visualEmbed_irrel = self.model.forward_visual_frontend(visualFeature[0].cuda())

                # Audio-Visual backend inference
                outsAV = self.model.forward_audio_visual_backend(audioEmbed, (visualEmbed_full, visualEmbed_rel, visualEmbed_irrel))

                labels = labels[0].reshape((-1)).cuda()
                _, predScore, _, _ = self.lossAV.forward(outsAV, labels)
                predScore = predScore[:, 1].detach().cpu().numpy()
                predScores.extend(predScore)

                # Disentanglement loss (evaluation mode)
                ndisent, nmi_rel, nmi_irrel, nmi_rel_irrel = self.disentanglement_loss(
                    visualEmbed_rel, visualEmbed_irrel, audioEmbed)

                # Accumulate metrics
                loss_disent += ndisent.detach().cpu().numpy()
                mi_rel += nmi_rel.detach().cpu().numpy()
                mi_irrel += nmi_irrel.detach().cpu().numpy()
                mi_rel_irrel += nmi_rel_irrel.detach().cpu().numpy()
                num += 1

        # Return disentanglement metrics
        disent_metrics = {
            'disent_loss': loss_disent / num,
            'mi_relevant_audio': mi_rel / num,
            'mi_irrelevant_audio': mi_irrel / num,
            'mi_relevant_irrelevant': mi_rel_irrel / num
        }

        # Save prediction results to CSV
        evalLines = open(evalOrig).read().splitlines()[1:]
        labels = pandas.Series(['SPEAKING_AUDIBLE' for _ in evalLines])
        scores = pandas.Series(predScores)
        evalRes = pandas.read_csv(evalOrig)
        evalRes['score'] = scores
        evalRes['label'] = labels
        evalRes.drop(['label_id'], axis=1, inplace=True)
        evalRes.drop(['instance_id'], axis=1, inplace=True)
        evalRes.to_csv(evalCsvSave, index=False)

        # Run AVA official mAP evaluation script
        cmd = f"python -O utils/get_ava_active_speaker_performance.py -g {evalOrig} -p {evalCsvSave}"
        mAP = float(str(subprocess.run(cmd, shell=True, stdout=PIPE, stderr=PIPE).stdout).split(' ')[2][:5])

        return mAP, disent_metrics

    def saveParameters(self, path):
        torch.save(self.state_dict(), path)

    def loadParameters(self, path):
        selfState = self.state_dict()
        loadedState = torch.load(path)
        for name, param in loadedState.items():
            origName = name
            if name not in selfState:
                name = name.replace("module.", "")
                if name not in selfState:
                    print("%s is not in the model." % origName)
                    continue
            if selfState[name].size() != loadedState[origName].size():
                sys.stderr.write("Wrong parameter size: %s, model: %s, loaded: %s" %
                                 (origName, selfState[name].size(), loadedState[origName].size()))
                continue
            selfState[name].copy_(param)
