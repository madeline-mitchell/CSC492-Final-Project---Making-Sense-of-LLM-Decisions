import os
import argparse
from datetime import datetime
import json
parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-mp', '--master_port', type=str, default='123314', help='Set the master port.')
parser.add_argument('-i', '--device_ids', type=str, default="0", help='Set the device (GPU ids). Split by @. E.g., 0@2@3.')
parser.add_argument('-nr', '--nr', default=0, type=int, help='ranking within the nodes')
parser.add_argument('-rc', '--round_count', type=int, default=0, help='Count the round of experiments.')
parser.add_argument('-ma', '--master_address', type=str, default='127.0.0.1', help='Set the master address.')
parser.add_argument('-li', '--log_iter', type=int, default=18, help='The number of iterations (batches) to log once.')
parser.add_argument('-seed', '--r_seed', type = int, default=42)
# -------------------------------------------------------------------------------------------------------------------
parser.add_argument('-setting', '--setting', type=str, default="--tokenemb", help='Set the setting for training.')
parser.add_argument('-d', '--dataset', type=str, default='Hotel',
                    help='Set the data set for training. All the data sets in the dataset folder are available.')
parser.add_argument('-samp', '--sample_size', type=int, default=10000,
                    help='Set the data set for training. All the data sets in the dataset folder are available.')
# ---------------------------------------------------------------------------------------------------------------
parser.add_argument('-pn', '--prototype_num', type=int, default=10)
parser.add_argument('-b', '--bert', type=str, default='all-mpnet-base-v2') #'all-mpnet-base-v2, Llama-3.2-3B， bge-large-en-v1.5, jina-embeddings-v2-base-en'
parser.add_argument('-hidden', '--hidden_dim', type=int, default=0)
parser.add_argument('-e', '--epoch', type=int, default=10, help='Set the total epoch.')
parser.add_argument('-ml','--max_length', type=int, default=512)
parser.add_argument('-tar', '--target_llm', type=str, default='Llama-3.1-8B-Instruct') #  
parser.add_argument('-loss', '--loss_type', type=str, default='cross_entropy') # cross_entropy
parser.add_argument('--freeze_bert', action='store_true', help='If set, freeze BERT parameters during training (default: False).')
# -------------------------------------------------------------------------------------------------------------

parser.add_argument('-bs', '--batch_size', type=int, default=16, help='Set the batch size.')
# --------------------------------------------------------------------------------------------------------------
parser.add_argument('-lr', '--learning_rate', type=float, default=0.002, help='Set the initial learning rate.')
# --------------------------------------------------------------------------------------------------------------
parser.add_argument('-wd', '--weight_decay', type=float, default=0.95, help='Set the weight decay for regularization.')
_args = parser.parse_args()
_args.folder_name = '_{}_setting_{}_emb_{}_sz_{}_target_llm_{}_loss_{}_e_{}_bs_{}_pNum_{}_lr{}'.format(
    _args.dataset, _args.setting, _args.bert, _args.sample_size, _args.target_llm, _args.loss_type, _args.epoch, _args.batch_size, _args.prototype_num, _args.learning_rate)
_args.folder = ''
_args.dataset_folder = ''
if _args.dataset in [ "Yelp", "Amazon", "IMDB", 'Hotel', "Steam"]:
    _args.num_classes = 2
elif _args.dataset in ["DBPedia", "Consumer"]:
    _args.num_classes = 4
if not os.path.exists('log_folder'):
    os.mkdir('log_folder')
# _args.folder_name = _args.folder_name + '_L' + _args.structure
_args.set_folder_path = os.path.join('log_folder', _args.dataset)
if not os.path.exists(_args.set_folder_path):
    os.mkdir(_args.set_folder_path)
_args.folder_path = os.path.join(_args.set_folder_path, _args.folder_name)
if not os.path.exists(_args.folder_path):
    os.mkdir(_args.folder_path)
_args.model_path = os.path.join(_args.folder_path, 'model.pth')
_args.log = os.path.join(_args.folder_path, 'log.txt')
_args.device_ids = list(map(int, _args.device_ids.strip().split('@')))
_args.gpus = len(_args.device_ids) 
_args.nodes = 1
_args.world_size = (_args.gpus * _args.nodes )
_args.batch_size = int(_args.batch_size)#int(_args.batch_size / _args.gpus)
_args.train_augmented_path = os.path.join(_args.dataset_folder, _args.dataset, _args.target_llm, "train", 'review_data_augmented.json')
_args.test_augmented_path = os.path.join(_args.dataset_folder, _args.dataset, _args.target_llm, "test", 'review_data_augmented.json')

_args.sharpen_gamma = 1.4
_args.lambda1 = 0.01
_args.lambda2 = 1
