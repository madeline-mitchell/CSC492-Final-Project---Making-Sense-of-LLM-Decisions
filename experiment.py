
import torch
import os
import sys
import logging
import matplotlib
from transformers import  get_linear_schedule_with_warmup
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import  AdamW
import torch.nn.functional as F

from torch.utils.tensorboard import SummaryWriter

from utils import *
from dataset_loader import *
from evaluation import *
from relevancy_map import * 
from SurrogateModel import *
from visualization import * 
import random
from torch.utils.data import Subset
from tqdm import tqdm



os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUTPUT_DIR = "/projects/zzhu20/Bowen/SurrogateModel_LLM/relevancy_maps/"
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
matplotlib.use('Agg')

def train_model(gpu, args):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:250"
    torch.manual_seed(args.r_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_file = args.log
    if gpu == 0:
        writer = SummaryWriter(args.folder_path)
        is_rank0 = True
    else:
        writer = None
        is_rank0 = False
    if is_rank0:
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        log_format = '%(asctime)s - [%(levelname)s] - %(message)s'
        if log_file is None:
            logging.basicConfig(level=logging.DEBUG, stream=sys.stdout, format=log_format)
        else:
            logging.basicConfig(level=logging.DEBUG, filename=log_file, filemode='w', format=log_format)


    # load augmented samples
    train_aug_path = args.train_augmented_path
    test_aug_path = args.test_augmented_path
    train_samples = load_augmented_samples(train_aug_path)
    test_samples = load_augmented_samples(test_aug_path)

    train_dataset = AugmentedReviewDataset(train_samples)
    test_dataset  = AugmentedReviewDataset(test_samples)
    if args.sample_size < len(train_dataset):
        train_dataset = Subset(train_dataset, random.sample(range(len(train_dataset)), args.sample_size))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)

    # model, optimizer, scheduler
    model = BERTClassifier(args).to(device)
    # centers  = model.cluster(train_loader)
    # model.prototype_vectors = nn.Parameter(torch.tensor(centers, dtype=torch.float32).to(device), requires_grad=True)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, eps=1e-8, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    best_acc = 0.0
    best_model_path = os.path.join(args.folder_path, "best_model.pt")

    for epoch in range(args.epoch):
        logging.info(f"Epoch {epoch+1}/{args.epoch}")
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc="Training"):  # type: ignore
            optimizer.zero_grad()
            review_texts = batch['review_texts']
            pseudo_label = batch['pseudo_label'].to(device)
            offsets       = batch['review_token_offsets']
            scores        = batch['review_token_scores']

            # derive hard labels from pseudo_label distribution
            true_labels = torch.argmax(pseudo_label, dim=1)

            # forward with labels to get logits and combined loss (classification + triplet)
            logits, loss = model(review_texts, offsets, scores, labels=true_labels)

            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == true_labels).sum().item()
            total += true_labels.size(0)

        avg_loss = epoch_loss / len(train_loader)
        train_acc = correct / total
        logging.info(f"Train Loss: {avg_loss:.4f}, Accuracy: {train_acc:.4f}")

        # evaluation
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):  # type: ignore
                review_texts = batch['review_texts']
                pseudo_label = batch['pseudo_label'].to(device)
                offsets       = batch['review_token_offsets']
                scores        = batch['review_token_scores']

                true_labels = torch.argmax(pseudo_label, dim=1).cuda()
                logits = model(review_texts, offsets, scores)
                loss = F.cross_entropy(logits, true_labels)

                test_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                test_correct += (preds == true_labels).sum().item()
                test_total += true_labels.size(0)

        avg_test_loss = test_loss / len(test_loader)
        test_acc = test_correct / test_total
        logging.info(f"Test Loss: {avg_test_loss:.4f}, Accuracy: {test_acc:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"Saved best model with accuracy {best_acc:.4f}")


def train_main(args):
    train_model(0, args)


if __name__ == '__main__':
    from args import _args
    os.makedirs(_args.folder_path, exist_ok=True)

    # 2) write the args out as JSON (or pickle, YAML, whatever you like)
    args_path = os.path.join(_args.folder_path, 'config.json')
    with open(args_path, 'w') as f:
        json.dump(vars(_args), f, indent=4)

    print(f"Saved args to {args_path}")
    train_main(_args)