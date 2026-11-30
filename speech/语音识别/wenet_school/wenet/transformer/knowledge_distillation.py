import random
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from wenet.transformer.asr_model import init_asr_model
from wenet.utils.common import IGNORE_ID, add_sos_eos


class KD(nn.Module):
    def __init__(self, configs_student, configs_teacher=None):
        '''

        :param configs_student: student模型的配置文件
        :param configs_teacher: teacher模型的配置文件
        :param method: KD的方法，支持PKD
        '''

        super(KD, self).__init__()
        self.student = init_asr_model(configs_student)
        if configs_teacher is not None:
            self.teacher = init_asr_model(configs_teacher)
            self.teacher.eval()
            for _, p in self.teacher.named_parameters():
                p.requires_grad = False
        else:
            self.teacher = None

        self.kd_config = configs_student['kd_conf']
        self.sos = configs_student['output_dim']
        self.eos = configs_student['output_dim']
        self.index = []
        # self.auto_level = configs_student['kd_conf']['level']

        if configs_student['kd_conf']['encoder_alpha'] is not None:
            self.encoder_alpha = configs_student['kd_conf']['encoder_alpha']
        else:
            self.encoder_alpha = 0.2
        if configs_student['kd_conf']['decoder_alpha'] is not None:
            self.decoder_alpha = configs_student['kd_conf']['decoder_alpha']
        else:
            self.decoder_alpha = 0.2

    def forward(self, feats, feats_lengths, target, target_lengths, epoch, batch_idx, cv=False, ys=None, uttid=None):
        if cv:
            self.student.eval()
            loss_hard, loss_att, loss_ctc, encoder_out_s, encoder_mask, logits_s, dec_outputs_s = self.student(feats,
                                                                                                               feats_lengths,
                                                                                                               target,
                                                                                                               target_lengths)
            return loss_hard, loss_att, loss_ctc, self.index

        else:
            self.student.train()

        if self.teacher is not None:
            # print("teacher is not none!!!")
            self.teacher.eval()
            with torch.no_grad():
                loss1, _, _, encoder_out_t, _, logits_t, dec_outputs_t = self.teacher(feats, feats_lengths, target,
                                                                                      target_lengths)

            loss_hard, loss_att, loss_ctc, encoder_out_s, encoder_mask, logits_s, dec_outputs_s = self.student(feats,
                                                                                                               feats_lengths,
                                                                                                               target,
                                                                                                               target_lengths)
            if self.kd_config['method'] == 'PKD':
                if self.kd_config['encoder']['kd']:
                    loss_pkd_e = self.PKD(encoder_out_s, encoder_out_t, index=[2, 5, 8, 11], mask=encoder_mask)
                    # alpha = self.kd_config['encoder']['alpha']
                    # alpha = 0.2
                    alpha = self.encoder_alpha
                else:
                    loss_pkd_e = torch.FloatTensor([0.0]).cuda()
                    alpha = 0.0

                if self.kd_config['decoder']['kd']:
                    _, ys_out_pad = add_sos_eos(target, self.sos, self.eos, IGNORE_ID)
                    ignore = ys_out_pad == IGNORE_ID  # (B,)
                    loss_pkd_d = self.PKD(dec_outputs_s, dec_outputs_t, index=[2, 5], mask=ignore.unsqueeze(-2))
                    # beta = self.kd_config['decoder']['beta']
                    # beta = 0.2
                    beta = self.decoder_alpha
                else:
                    loss_pkd_d = torch.FloatTensor([0.0]).cuda()
                    beta = 0.0

                loss_pkd = alpha * loss_pkd_e + beta * loss_pkd_d
                loss = loss_hard + loss_pkd
                return loss, loss_hard, loss_pkd

            elif self.kd_config['method'] == 'MeanKD':
                if self.kd_config['encoder']['kd']:
                    index = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11]]
                    loss_mlfd_e = self.MeanKD(encoder_out_s, encoder_out_t, index, encoder_mask)
                    alpha = 0.2
                loss_mlfd = alpha * loss_mlfd_e
                loss = loss_hard + loss_mlfd
                return loss, loss_hard, loss_mlfd
            elif self.kd_config['method'] == 'PretrainWKD':
                if self.kd_config['encoder']['kd']:
                    index = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11]]
                    loss_mlfd_e = self.MeanKD(encoder_out_s, encoder_out_t, index, encoder_mask)
                    alpha = 0.2
                loss_mlfd = alpha * loss_mlfd_e
                loss = loss_hard + loss_mlfd
                return loss, loss_hard, loss_mlfd

        else:
            loss_hard, loss_att, loss_ctc, encoder_out_s, encoder_mask, logits_s, dec_outputs_s = self.student(feats,
                                                                                                               feats_lengths,
                                                                                                               target,
                                                                                                               target_lengths)
            return loss_hard, loss_att, loss_ctc

    def PKD(self, output_s, output_t, index, mask=None):
        """
        Patient KD
        :param output_s: student模型的隐层输出 List[B x T x D, B x T x D, ...]
        :param output_t: teacher模型的隐层输出 List[B x T x D, B x T x D, ...]
        :param index: teacher模型被选择的层id, 从0开始编号, eg: [1,2,3,4]
        :return: PKD loss
        """
        d_s = output_s[0].shape[2]
        d_t = output_t[0].shape[2]
        assert d_s == d_t, "the dims of T and S should be same"
        batch = output_s[0].shape[0]

        output_t = [output_t[i].masked_fill(~mask.transpose(1, 2), 0.0) for i in index]
        output_s = [output_s[i].masked_fill(~mask.transpose(1, 2), 0.0) for i in range(len(index))]

        criterion = nn.MSELoss(reduce=True, size_average=False)
        # criterion = nn.MSELoss(reduction="sum")
        loss = 0.0
        for i in range(len(index)):
            loss += criterion(
                output_s[i] / torch.norm(output_s[i], p=float('inf'), dim=(1, 2)).unsqueeze(1).unsqueeze(2),
                output_t[i] / torch.norm(output_t[i], p=float('inf'), dim=(1, 2)).unsqueeze(1).unsqueeze(2)) / (
                            batch * len(index))
        return loss

    def CKD(self, logits_s, logits_t, mask):
        """
        最原始的KD算法. Hinton 2015
        :param logits_s: student模型的logits B x T x Vocab_size
        :param logits_t: teacher模型的logits  B x T x Vocab_size
        :param mask: targets padding对应的mask. (B x T) x 1
        :return:
        """
        criterion = nn.KLDivLoss(reduction="none")
        batch = logits_s.shape[0]
        vocab_size = logits_s.shape[2]
        logits_s = logits_s.view(-1, vocab_size)  # (B x T) x Vocab_size
        logits_t = logits_t.view(-1, vocab_size)  # (B x T) x Vocab_size
        loss = criterion(torch.log_softmax(logits_s, dim=1), torch.softmax(logits_t, dim=1))
        loss = loss.masked_fill(mask, 0).sum() / batch
        return loss