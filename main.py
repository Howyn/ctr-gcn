#!/usr/bin/env python
from __future__ import print_function

import argparse
import inspect
import os
import pickle
import random
import re
import shutil
import sys
import time
from collections import OrderedDict
import traceback
from sklearn.metrics import confusion_matrix
import csv
import numpy as np
import glob

# torch
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml
from tensorboardX import SummaryWriter
from tqdm import tqdm

from torchlight import DictAction
from model.optimizer import optimizer_parameters


import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (2048, rlimit[1]))

def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def init_worker_seed(worker_id):
    # DataLoader assigns each worker a distinct seed; workers do no CUDA work.
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)

def import_class(import_str):
    mod_str, _sep, class_str = import_str.rpartition('.')
    __import__(mod_str)
    try:
        return getattr(sys.modules[mod_str], class_str)
    except AttributeError:
        raise ImportError('Class %s cannot be found (%s)' % (class_str, traceback.format_exception(*sys.exc_info())))

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')


def checkpoint_position(path):
    """Return completed epoch/step from this trainer's weights-only filename."""
    match = re.fullmatch(r'runs-(\d+)-(\d+)\.pt', os.path.basename(os.fspath(path)))
    if match is None:
        raise ValueError('Expected a runs-{{epoch}}-{{step}}.pt checkpoint: {}'.format(path))
    epoch, step = map(int, match.groups())
    if epoch < 1:
        raise ValueError('Checkpoint epoch must be positive: {}'.format(path))
    return epoch, step


def get_parser():
    # parameter priority: command line > config > default
    parser = argparse.ArgumentParser(
        description='Spatial Temporal Graph Convolution Network')
    parser.add_argument(
        '--work-dir',
        default='./work_dir/temp',
        help='the work folder for storing results')

    parser.add_argument('-model_saved_name', default='')
    parser.add_argument(
        '--config',
        default='./config/nturgbd-cross-view/test_bone.yaml',
        help='path to the configuration file')

    # processor
    parser.add_argument(
        '--phase', default='train', help='must be train or test')
    parser.add_argument('--train-final-only', action='store_true',
                        help='save the final epoch without loading the test split')
    parser.add_argument('--checkpoint-epochs', type=int, nargs='*', default=[],
                        help='additional 1-based epochs to save in train-final-only mode')
    parser.add_argument(
        '--save-score',
        type=str2bool,
        default=False,
        help='if ture, the classification score will be stored')

    # visulize and debug
    parser.add_argument(
        '--seed', type=int, default=1, help='random seed for pytorch')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=100,
        help='the interval for printing messages (#iteration)')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=1,
        help='the interval for storing models (#iteration)')
    parser.add_argument(
        '--save-epoch',
        type=int,
        default=30,
        help='the start epoch to save model (#iteration)')
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=5,
        help='the interval for evaluating models (#iteration)')
    parser.add_argument(
        '--print-log',
        type=str2bool,
        default=True,
        help='print logging or not')
    parser.add_argument(
        '--show-topk',
        type=int,
        default=[1, 5],
        nargs='+',
        help='which Top K accuracy will be shown')

    # feeder
    parser.add_argument(
        '--feeder', default='feeder.feeder', help='data loader will be used')
    parser.add_argument(
        '--num-worker',
        type=int,
        default=32,
        help='the number of worker for data loader')
    parser.add_argument(
        '--train-feeder-args',
        action=DictAction,
        default=dict(),
        help='the arguments of data loader for training')
    parser.add_argument(
        '--test-feeder-args',
        action=DictAction,
        default=dict(),
        help='the arguments of data loader for test')

    # model
    parser.add_argument('--model', default=None, help='the model will be used')
    parser.add_argument(
        '--model-args',
        action=DictAction,
        default=dict(),
        help='the arguments of model')
    parser.add_argument(
        '--weights',
        default=None,
        help='the weights for network initialization')
    parser.add_argument('--prior-best-weights', default=None,
                        help='previous clean-best weights to retain during weights-only continuation; '
                             'requires --weights and --start-epoch; optimizer/scaler/RNG are not restored')
    parser.add_argument(
        '--ignore-weights',
        type=str,
        default=[],
        nargs='+',
        help='the name of weights which will be ignored in the initialization')

    # optim
    parser.add_argument(
        '--base-lr', type=float, default=0.01, help='initial learning rate')
    parser.add_argument(
        '--step',
        type=int,
        default=[20, 40, 60],
        nargs='+',
        help='the epoch where optimizer reduce the learning rate')
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        nargs='+',
        help='the indexes of GPUs for training or testing')
    parser.add_argument('--optimizer', default='SGD', help='type of optimizer')
    parser.add_argument(
        '--nesterov', type=str2bool, default=False, help='use nesterov or not')
    parser.add_argument(
        '--batch-size', type=int, default=256, help='training batch size')
    parser.add_argument(
        '--test-batch-size', type=int, default=256, help='test batch size')
    parser.add_argument(
        '--start-epoch',
        type=int,
        default=0,
        help='start training from which epoch')
    parser.add_argument(
        '--num-epoch',
        type=int,
        default=80,
        help='stop training in which epoch')
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.0005,
        help='weight decay for optimizer')
    parser.add_argument(
        '--lr-decay-rate',
        type=float,
        default=0.1,
        help='decay rate for learning rate')
    parser.add_argument('--warm_up_epoch', type=int, default=0)
    parser.add_argument('--respect-no-weight-decay', type=str2bool, default=False,
                        help='honor upstream parameter _no_weight_decay markers (Mamba A_log/D)')
    parser.add_argument('--amp', type=str2bool, default=False,
                        help='use CUDA float16 automatic mixed precision')
    parser.add_argument('--fast', type=str2bool, default=False,
                        help='enable cuDNN tuning, TF32 and persistent pinned data loading')
    parser.add_argument('--cpu-threads', type=int, default=4,
                        help='CPU threads for the main process in fast mode')
    parser.add_argument('--benchmark-batches', type=int, default=50,
                        help='timed batches per split for --phase benchmark')
    parser.add_argument('--benchmark-warmup', type=int, default=10,
                        help='untimed warmup batches per split for --phase benchmark')

    return parser


class Processor():
    """ 
        Processor for Skeleton-based Action Recgnition
    """

    def __init__(self, arg):
        self.arg = arg
        self.save_arg()
        if arg.phase == 'train':
            if not arg.train_feeder_args['debug']:
                arg.model_saved_name = os.path.join(arg.work_dir, 'runs')
                if os.path.isdir(arg.model_saved_name):
                    print('log_dir: ', arg.model_saved_name, 'already exist')
                    answer = input('delete it? y/n:')
                    if answer == 'y':
                        shutil.rmtree(arg.model_saved_name)
                        print('Dir removed: ', arg.model_saved_name)
                        input('Refresh the website of tensorboard by pressing any keys')
                    else:
                        print('Dir not removed: ', arg.model_saved_name)
                self.train_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'train'), 'train')
                self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'val'), 'val')
            else:
                self.train_writer = self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'test'), 'test')
        self.global_step = 0
        # pdb.set_trace()
        self.load_model()

        if self.arg.phase == 'model_size':
            pass
        else:
            self.load_optimizer()
            self.load_data()
        self.lr = self.arg.base_lr
        self.best_acc = 0
        self.best_acc_epoch = 0

        self.model = self.model.cuda(self.output_device)
        self.scaler = torch.amp.GradScaler('cuda', enabled=arg.amp)

        if type(self.arg.device) is list:
            if len(self.arg.device) > 1:
                self.model = nn.DataParallel(
                    self.model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()
        loader_options = dict(
            num_workers=self.arg.num_worker,
            worker_init_fn=init_worker_seed if self.arg.fast else init_seed,
            pin_memory=self.arg.fast,
        )
        if self.arg.fast and self.arg.num_worker > 0:
            loader_options.update(persistent_workers=True, prefetch_factor=2)
        if self.arg.phase in ('train', 'benchmark'):
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                drop_last=True,
                **loader_options)
        if getattr(self.arg, 'train_final_only', False):
            return
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=Feeder(**self.arg.test_feeder_args),
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            drop_last=False,
            **loader_options)

    def forward_loss(self, data, label):
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.arg.amp):
            output = self.model(data)
            loss = self.loss(output, label)
        return output, loss

    def train_batch(self, data, label):
        self.optimizer.zero_grad(set_to_none=True)
        output, loss = self.forward_loss(data, label)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return output, loss

    def benchmark(self):
        """Measure real data loading, transfers and computation without saving a model."""
        if self.arg.benchmark_batches < 1 or self.arg.benchmark_warmup < 1:
            raise ValueError('Benchmark batches and warmup must both be positive.')
        epoch_seconds = 0.0
        for split in ('train', 'test'):
            loader = self.data_loader[split]
            warmup = self.arg.benchmark_warmup
            count = min(self.arg.benchmark_batches, len(loader) - warmup)
            if count < 1:
                raise ValueError('Not enough batches for the requested benchmark warmup.')
            self.model.train(split == 'train')
            if split == 'train':
                self.adjust_learning_rate(0)
            iterator = iter(loader)
            # Iteration starts before timing; measured time includes fetching each batch.
            measured_samples = 0
            losses = []
            start = None
            for batch_idx in range(warmup + count):
                if batch_idx == warmup:
                    torch.cuda.synchronize(self.output_device)
                    torch.cuda.reset_peak_memory_stats(self.output_device)
                    start = time.perf_counter()
                data, label, _ = next(iterator)
                data = data.to(self.output_device, dtype=torch.float32, non_blocking=self.arg.fast)
                label = label.to(self.output_device, dtype=torch.long, non_blocking=self.arg.fast)
                with torch.set_grad_enabled(split == 'train'):
                    if split == 'train':
                        output, loss = self.train_batch(data, label)
                    else:
                        output, loss = self.forward_loss(data, label)
                        # Match evaluation's transfer of class scores to the CPU.
                        output.float().cpu().numpy()
                losses.append(loss.detach())
                if batch_idx >= warmup:
                    measured_samples += data.shape[0]
            torch.cuda.synchronize(self.output_device)
            elapsed = time.perf_counter() - start
            if not torch.isfinite(torch.stack(losses)).all().item():
                raise RuntimeError('Non-finite loss during benchmark; do not start training.')
            seconds_per_batch = elapsed / count
            split_seconds = seconds_per_batch * len(loader)
            epoch_seconds += split_seconds
            self.print_log(
                'BENCHMARK {}: {:.3f} s/batch, {:.1f} samples/s, '
                'estimated {:.1f} s/epoch, peak allocated {:.2f} GiB'.format(
                    split, seconds_per_batch, measured_samples / elapsed, split_seconds,
                    torch.cuda.max_memory_allocated(self.output_device) / (1024 ** 3)))
        self.print_log('BENCHMARK projected {} epochs + final test: {:.2f} hours '
                       '(excludes startup, checkpoint/log writes; allow extra time).'.format(
                           self.arg.num_epoch,
                           (epoch_seconds * self.arg.num_epoch + split_seconds) / 3600))
        self.print_log('Benchmark updated disposable weights; no checkpoint was saved. '
                       'Start a fresh training process for the actual experiment.')

    def load_model(self):
        output_device = self.arg.device[0] if type(self.arg.device) is list else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)
        shutil.copy2(inspect.getfile(Model), self.arg.work_dir)
        print(Model)
        self.model = Model(**self.arg.model_args)
        print(self.model)
        self.loss = nn.CrossEntropyLoss().cuda(output_device)

        if self.arg.weights:
            strict_weights = self.arg.prior_best_weights or getattr(self.arg, 'train_final_only', False)
            try:
                _, self.global_step = checkpoint_position(self.arg.weights)
            except ValueError:
                if strict_weights:
                    raise
                self.global_step = 0
            self.print_log('Load weights from {}.'.format(self.arg.weights))
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'r') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights, map_location='cpu', weights_only=True)

            weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in weights.items()])

            keys = list(weights.keys())
            for w in self.arg.ignore_weights:
                for key in keys:
                    if w in key:
                        if weights.pop(key, None) is not None:
                            self.print_log('Sucessfully Remove Weights: {}.'.format(key))
                        else:
                            self.print_log('Can Not Remove Weights: {}.'.format(key))

            if strict_weights:
                if self.arg.ignore_weights:
                    raise ValueError('Weights-only continuation must not ignore model weights.')
                self.model.load_state_dict(weights, strict=True)
                return
            try:
                self.model.load_state_dict(weights)
            except:
                state = self.model.state_dict()
                diff = list(set(state.keys()).difference(set(weights.keys())))
                print('Can not find these weights:')
                for d in diff:
                    print('  ' + d)
                state.update(weights)
                self.model.load_state_dict(state)

    def load_optimizer(self):
        parameters, exempt_names = optimizer_parameters(
            self.model, self.arg.weight_decay, self.arg.respect_no_weight_decay)
        if self.arg.respect_no_weight_decay:
            self.print_log('No-weight-decay parameters: {}'.format(exempt_names))
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                parameters,
                lr=self.arg.base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                parameters,
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        else:
            raise ValueError()

        self.print_log('using warm up, epoch: {}'.format(self.arg.warm_up_epoch))

    def save_arg(self):
        # save arg
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open('{}/config.yaml'.format(self.arg.work_dir), 'w') as f:
            f.write(f"# command line: {' '.join(sys.argv)}\n\n")
            yaml.dump(arg_dict, f)

    def adjust_learning_rate(self, epoch):
        if self.arg.optimizer == 'SGD' or self.arg.optimizer == 'Adam':
            if epoch < self.arg.warm_up_epoch:
                lr = self.arg.base_lr * (epoch + 1) / self.arg.warm_up_epoch
            else:
                lr = self.arg.base_lr * (
                        self.arg.lr_decay_rate ** np.sum(epoch >= np.array(self.arg.step)))
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr
        else:
            raise ValueError()

    def print_time(self):
        localtime = time.asctime(time.localtime(time.time()))
        self.print_log("Local current time :  " + localtime)

    def print_log(self, str, print_time=True):
        if print_time:
            localtime = time.asctime(time.localtime(time.time()))
            str = "[ " + localtime + ' ] ' + str
        print(str)
        if self.arg.print_log:
            with open('{}/log.txt'.format(self.arg.work_dir), 'a') as f:
                print(str, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        split_time = time.time() - self.cur_time
        self.record_time()
        return split_time

    def train(self, epoch, save_model=False):
        self.model.train()
        self.print_log('Training epoch: {}'.format(epoch + 1))
        loader = self.data_loader['train']
        lr = self.adjust_learning_rate(epoch)
        self.print_log(f'Learning rate: {lr:g}')

        loss_value = []
        acc_value = []
        self.train_writer.add_scalar('epoch', epoch, self.global_step)
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)
        process = tqdm(loader, ncols=40)
        epoch_start = time.perf_counter()

        for batch_idx, (data, label, index) in enumerate(process):
            self.global_step += 1
            with torch.no_grad():
                data = data.to(self.output_device, dtype=torch.float32, non_blocking=self.arg.fast)
                label = label.to(self.output_device, dtype=torch.long, non_blocking=self.arg.fast)
            timer['dataloader'] += self.split_time()

            # forward
            output, loss = self.train_batch(data, label)

            loss_value.append(loss.detach())
            timer['model'] += self.split_time()

            value, predict_label = torch.max(output.data, 1)
            acc = torch.mean((predict_label == label.data).float())
            acc_value.append(acc.detach())
            if not self.arg.fast or self.global_step % self.arg.log_interval == 0:
                self.train_writer.add_scalar('acc', acc.item(), self.global_step)
                self.train_writer.add_scalar('loss', loss.item(), self.global_step)

            # statistics
            self.lr = self.optimizer.param_groups[0]['lr']
            if not self.arg.fast or self.global_step % self.arg.log_interval == 0:
                self.train_writer.add_scalar('lr', self.lr, self.global_step)
            timer['statistics'] += self.split_time()

        # statistics of time consumption and loss
        proportion = {
            k: '{:02d}%'.format(int(round(v * 100 / sum(timer.values()))))
            for k, v in timer.items()
        }
        self.print_log(
            '\tMean training loss: {:.4f}.  Mean training acc: {:.2f}%.'.format(
                torch.stack(loss_value).mean().item(), torch.stack(acc_value).mean().item()*100))
        self.print_log('Training epoch wall time: {:.1f} s'.format(time.perf_counter() - epoch_start))
        self.print_log('\tTime consumption: [Data]{dataloader}, [Network]{model}'.format(**proportion))

        if save_model:
            state_dict = self.model.state_dict()
            weights = OrderedDict([[k.split('module.')[-1], v.cpu()] for k, v in state_dict.items()])

            torch.save(weights, self.arg.model_saved_name + '-' + str(epoch+1) + '-' + str(int(self.global_step)) + '.pt')

    def eval(self, epoch, save_score=False, loader_name=['test'], wrong_file=None, result_file=None):
        if wrong_file is not None:
            f_w = open(wrong_file, 'w')
        if result_file is not None:
            f_r = open(result_file, 'w')
        self.model.eval()
        self.print_log('Eval epoch: {}'.format(epoch + 1))
        for ln in loader_name:
            loss_value = []
            score_frag = []
            label_list = []
            pred_list = []
            step = 0
            process = tqdm(self.data_loader[ln], ncols=40)
            for batch_idx, (data, label, index) in enumerate(process):
                label_list.append(label)
                with torch.no_grad():
                    data = data.to(self.output_device, dtype=torch.float32, non_blocking=self.arg.fast)
                    label = label.to(self.output_device, dtype=torch.long, non_blocking=self.arg.fast)
                    output, loss = self.forward_loss(data, label)
                    score_frag.append(output.detach().float().cpu().numpy())
                    loss_value.append(loss.data.item())

                    _, predict_label = torch.max(output.data, 1)
                    pred_list.append(predict_label.data.cpu().numpy())
                    step += 1

                if wrong_file is not None or result_file is not None:
                    predict = list(predict_label.cpu().numpy())
                    true = list(label.data.cpu().numpy())
                    for i, x in enumerate(predict):
                        if result_file is not None:
                            f_r.write(str(x) + ',' + str(true[i]) + '\n')
                        if x != true[i] and wrong_file is not None:
                            f_w.write(str(index[i]) + ',' + str(x) + ',' + str(true[i]) + '\n')
            score = np.concatenate(score_frag)
            loss = np.mean(loss_value)
            if 'ucla' in self.arg.feeder:
                self.data_loader[ln].dataset.sample_name = np.arange(len(score))
            accuracy = self.data_loader[ln].dataset.top_k(score, 1)
            if accuracy > self.best_acc:
                self.best_acc = accuracy
                self.best_acc_epoch = epoch + 1

            print('Accuracy: ', accuracy, ' model: ', self.arg.model_saved_name)
            if self.arg.phase == 'train':
                self.val_writer.add_scalar('loss', loss, self.global_step)
                self.val_writer.add_scalar('acc', accuracy, self.global_step)

            score_dict = dict(
                zip(self.data_loader[ln].dataset.sample_name, score))
            self.print_log('\tMean {} loss of {} batches: {}.'.format(
                ln, len(self.data_loader[ln]), np.mean(loss_value)))
            for k in self.arg.show_topk:
                self.print_log('\tTop{}: {:.2f}%'.format(
                    k, 100 * self.data_loader[ln].dataset.top_k(score, k)))

            if save_score:
                with open('{}/epoch{}_{}_score.pkl'.format(
                        self.arg.work_dir, epoch + 1, ln), 'wb') as f:
                    pickle.dump(score_dict, f)

            # acc for each class:
            label_list = np.concatenate(label_list)
            pred_list = np.concatenate(pred_list)
            confusion = confusion_matrix(label_list, pred_list)
            list_diag = np.diag(confusion)
            list_raw_sum = np.sum(confusion, axis=1)
            each_acc = list_diag / list_raw_sum
            with open('{}/epoch{}_{}_each_class_acc.csv'.format(self.arg.work_dir, epoch + 1, ln), 'w') as f:
                writer = csv.writer(f)
                writer.writerow(each_acc)
                writer.writerows(confusion)

    def initialize_prior_best(self):
        """Re-evaluate/import an earlier best without changing the resumed model.

        Historical checkpoints contain model weights only. This preserves the
        best candidate across the interruption, not optimizer/scaler continuity.
        """
        path = self.arg.prior_best_weights
        if not path:
            return
        if not self.arg.weights or self.arg.phase != 'train':
            raise ValueError('--prior-best-weights requires training with --weights.')
        prior_epoch, _ = checkpoint_position(path)
        completed_epoch, _ = checkpoint_position(self.arg.weights)
        if completed_epoch != self.arg.start_epoch or prior_epoch > completed_epoch:
            raise ValueError('Continuation start epoch must match the latest checkpoint, '
                             'and prior-best epoch must not be later.')
        sources = list(dict.fromkeys((os.fspath(path), os.fspath(self.arg.weights))))
        destinations = [os.path.join(self.arg.work_dir, os.path.basename(source)) for source in sources]
        for source, target in zip(sources, destinations):
            if os.path.abspath(source) == os.path.abspath(target) or os.path.exists(target):
                raise ValueError('Continuation checkpoint destination already exists; '
                                 'use a new continuation work directory.')
        weights = torch.load(path, map_location='cpu', weights_only=True)
        weights = OrderedDict((key.removeprefix('module.'), value) for key, value in weights.items())
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        current = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        modes = [(module, module.training) for module in self.model.modules()]
        old_step, old_best, old_best_epoch = self.global_step, self.best_acc, self.best_acc_epoch
        rng = (torch.get_rng_state(), np.random.get_state(), random.getstate(),
               torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        succeeded = False
        try:
            model.load_state_dict(weights, strict=True)
            self.best_acc = float('-inf')
            self.best_acc_epoch = 0
            self.print_log('Re-evaluate previous clean-best checkpoint: {}'.format(path))
            self.eval(prior_epoch - 1, save_score=False, loader_name=['test'])
            if not np.isfinite(self.best_acc) or not 0 <= self.best_acc <= 1:
                raise ValueError('Previous best checkpoint produced invalid clean accuracy.')
            self.best_acc_epoch = prior_epoch
            if os.path.abspath(path) != os.path.abspath(self.arg.weights):
                # The latest weights are saved before evaluation; an interrupted
                # epoch may never have received its clean test evaluation.
                model.load_state_dict(current, strict=True)
                self.print_log('Evaluate latest completed training checkpoint: {}'.format(self.arg.weights))
                self.eval(completed_epoch - 1, save_score=False, loader_name=['test'])
                if not np.isfinite(self.best_acc) or not 0 <= self.best_acc <= 1:
                    raise ValueError('Latest checkpoint produced invalid clean accuracy.')
            # Both pre-interruption candidates remain eligible for final best
            # selection even if no remaining epoch exceeds their clean score.
            for source, target in zip(sources, destinations):
                shutil.copy2(source, target)
            succeeded = True
        finally:
            model.load_state_dict(current, strict=True)
            for module, training in modes:
                module.training = training
            self.global_step = old_step
            torch.set_rng_state(rng[0])
            np.random.set_state(rng[1])
            random.setstate(rng[2])
            if rng[3] is not None:
                torch.cuda.set_rng_state_all(rng[3])
            if not succeeded:
                self.best_acc, self.best_acc_epoch = old_best, old_best_epoch
        self.print_log('Retained prior best: epoch {}, clean {:.4f}%.'.format(
            self.best_acc_epoch, 100 * self.best_acc))
        self.print_log('WEIGHTS-ONLY CONTINUATION: optimizer momentum, AMP scaler and '
                       'historical RNG state were not saved and cannot be restored.')

    def start(self):
        if getattr(self.arg, 'train_final_only', False):
            start_epoch = getattr(self.arg, 'start_epoch', 0)
            if start_epoch:
                self.print_log('Continuing from model weights with a fresh optimizer, AMP scaler and RNG state.')
            save_epochs = set(getattr(self.arg, 'checkpoint_epochs', ()))
            save_epochs.add(self.arg.num_epoch)
            for epoch in range(start_epoch, self.arg.num_epoch):
                self.train(epoch, save_model=epoch + 1 in save_epochs)
            self.print_log(f'Final checkpoint saved at epoch {self.arg.num_epoch}.')
        elif self.arg.phase == 'benchmark':
            self.benchmark()
        elif self.arg.phase == 'train':
            self.print_log('Parameters:\n{}\n'.format(str(vars(self.arg))))
            if not self.arg.weights:
                self.global_step = self.arg.start_epoch * len(self.data_loader['train']) / self.arg.batch_size
            self.initialize_prior_best()
            def count_parameters(model):
                return sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.print_log(f'# Parameters: {count_parameters(self.model)}')
            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                save_model = (((epoch + 1) % self.arg.save_interval == 0) or (
                        epoch + 1 == self.arg.num_epoch)) and (epoch+1) > self.arg.save_epoch

                self.train(epoch, save_model=save_model)

                self.eval(epoch, save_score=self.arg.save_score, loader_name=['test'])

            # test the best model
            weights_path = glob.glob(os.path.join(self.arg.work_dir, 'runs-'+str(self.best_acc_epoch)+'-*.pt'))[0]
            weights = torch.load(weights_path, map_location='cpu', weights_only=True)
            if type(self.arg.device) is list:
                if len(self.arg.device) > 1:
                    weights = OrderedDict([['module.'+k, v.cuda(self.output_device)] for k, v in weights.items()])
            self.model.load_state_dict(weights)

            wf = weights_path.replace('.pt', '_wrong.txt')
            rf = weights_path.replace('.pt', '_right.txt')
            self.arg.print_log = False
            self.eval(epoch=0, save_score=True, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.arg.print_log = True


            num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.print_log(f'Best accuracy: {self.best_acc}')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(f'Model total number of params: {num_params}')
            self.print_log(f'Weight decay: {self.arg.weight_decay}')
            self.print_log(f'Base LR: {self.arg.base_lr}')
            self.print_log(f'Batch Size: {self.arg.batch_size}')
            self.print_log(f'Test Batch Size: {self.arg.test_batch_size}')
            self.print_log(f'seed: {self.arg.seed}')

        elif self.arg.phase == 'test':
            wf = self.arg.weights.replace('.pt', '_wrong.txt')
            rf = self.arg.weights.replace('.pt', '_right.txt')

            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')
            self.arg.print_log = False
            self.print_log('Model:   {}.'.format(self.arg.model))
            self.print_log('Weights: {}.'.format(self.arg.weights))
            self.eval(epoch=0, save_score=self.arg.save_score, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.print_log('Done.\n')

if __name__ == '__main__':
    parser = get_parser()

    # load arg form config file
    p = parser.parse_args()
    if p.config is not None:
        with open(p.config, 'r') as f:
            default_arg = yaml.safe_load(f)
        key = vars(p).keys()
        for k in default_arg.keys():
            if k not in key:
                print('WRONG ARG: {}'.format(k))
                assert (k in key)
        parser.set_defaults(**default_arg)

    arg = parser.parse_args()
    if arg.train_final_only:
        if arg.phase != 'train' or arg.prior_best_weights:
            parser.error('--train-final-only requires training without prior-best selection')
        if arg.weights:
            try:
                source_epoch, _ = checkpoint_position(arg.weights)
            except ValueError as error:
                parser.error(str(error))
            if source_epoch != arg.start_epoch or arg.start_epoch >= arg.num_epoch:
                parser.error('--train-final-only requires the checkpoint epoch to match --start-epoch before the final epoch')
        elif arg.start_epoch:
            parser.error('--train-final-only requires --weights to continue from a nonzero epoch')
    init_seed(arg.seed)
    if arg.fast:
        torch.set_num_threads(arg.cpu_threads)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    processor = Processor(arg)
    processor.start()
