# -*- coding: utf-8 -*-
# DEBERTA-V3-Finetune.py
# KOELECTRA-Finetune.py 를 그대로 두고, 영어 리뷰 / DeBERTa-v3 에 필요한 부분만 바꿨다.
# 바꾼 줄에는 모두 # [변경] 주석을 달아 두었다.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
# [변경] Electra 전용 클래스 -> DeBERTa-v3 를 불러오는 Auto 클래스
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup, logging
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device: ",device)

# [변경] 모델 이름과 라벨 수를 위쪽에 모아 둠
MODEL_NAME = "microsoft/deberta-v3-base"   # 미리 받아 둔 폴더가 있으면 그 경로로 바꾸면 된다
NUM_LABELS = 4                             # 긍정/부정/중립/관계없음

#1. 경고 메시지 제거
logging.set_verbosity_error()

#2. 데이터 로드
train_data_path = "reviews_en_labeled.txt"   # [변경] 영어 리뷰 학습 데이터 (탭 구분, document/label)
dataset = pd.read_csv(train_data_path, sep='\t').dropna(axis=0)
text = list(dataset['document'].values)
label = dataset['label'].values

num_to_print = 3
print("===데이터 확인===")
for j in range(num_to_print):
    print(f"영어 리뷰: {text[j][:20]}, \t라벨 :  {label[j]}")   # [변경] 문구만 수정
print(f"\t*학습 데이터의 수: {len(text)}")
# [변경] 2분류 -> 4분류라 라벨별 개수를 모두 출력
for c in range(NUM_LABELS):
    print(f"\t*라벨 {c} 데이터 수: {list(label).count(c)}")

#3. 텍스트 토큰화
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)   # [변경]
# [변경] max_len -> max_length (원본의 max_len 은 인자명이 틀려서 무시되고 512로 패딩됨)
inputs = tokenizer(text, truncation=True, max_length=256, add_special_tokens=True,
                   padding="max_length")
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
print("\n===토큰화 결과===")
for j in range(num_to_print):
    print(f"{j+1}번째 데이터")
    print("== 토큰 ==")
    print(input_ids[j])
    print("== 어텐션 마스크 ==")
    print(attention_mask[j])

#4. 데이터 분리
train, valid, train_y, valid_y = train_test_split(input_ids, label, test_size=0.2, random_state=2026)
train_masks, valid_masks, _, _ = train_test_split(attention_mask, label, test_size=0.2, random_state=2026)

# 5. pytorch의 데이터로더 설정
batch_size = 32
train_inputs = torch.tensor(train)
train_labels = torch.tensor(train_y)
train_masks = torch.tensor(train_masks)
train_data = TensorDataset(train_inputs, train_labels, train_masks)
train_sampler = RandomSampler(train_data)
train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=batch_size)

valid_inputs = torch.tensor(valid)
valid_labels = torch.tensor(valid_y)
valid_masks = torch.tensor(valid_masks)
valid_data = TensorDataset(valid_inputs, valid_labels, valid_masks)
valid_sampler = SequentialSampler(valid_data)
valid_dataloader = DataLoader(valid_data, sampler=valid_sampler, batch_size=batch_size)

# [변경] 모델 클래스와 num_labels
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
model.to(device)
# [변경] lr 1e-04 -> 2e-05. DeBERTa-v3 는 1e-04 에서 학습이 발산한다
optimizer = torch.optim.Adam(model.parameters(), lr=2e-05, eps=1e-06, betas=(0.9, 0.999))

epoch = 4
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=len(train_dataloader) * epoch)
epoch_results = []

# 7 학습 진행 (중간에 학습 데이터와 검증 데이터의 정확도률 계산)
for e in range(0, epoch):
    model.train()
    total_train_loss = 0
    progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {e+1}", leave=False)

    for batch in progress_bar:
        batch_ids, batch_label, batch_mask  = tuple(t.to(device) for t in batch)
        model.zero_grad()

        outputs = model(batch_ids, attention_mask=batch_mask, labels=batch_label)
        loss = outputs.loss
        total_train_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        progress_bar.set_postfix({"loss": loss.item()})

    avg_train_loss = total_train_loss / len(train_dataloader)
    # === 학습 종료

    model.eval()
    progress_bar = tqdm(train_dataloader, desc=f"Validation Epoch {e+1}", leave=False)
    train_preds = []; train_true = []
    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        train_preds.extend(preds.cpu().numpy())
        train_true.extend(batch_label.cpu().numpy())
    # [변경] 괄호 위치 교정. 원본은 np.sum(preds) == true/len 형태라 정확도가 계산되지 않는다
    train_accuracy = np.sum(np.array(train_preds) == np.array(train_true)) / len(train_preds)

    progress_bar = tqdm(valid_dataloader, desc=f"Validation Epoch {e+1}", leave=False)
    valid_preds = []; valid_true = []
    for batch in progress_bar:
        batch_ids, batch_label, batch_mask = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        valid_preds.extend(preds.cpu().numpy())
        valid_true.extend(batch_label.cpu().numpy())   # [변경] valid.extend -> valid_true.extend
    # [변경] 위와 같은 괄호 교정
    valid_accuracy = np.sum(np.array(valid_preds) == np.array(valid_true)) / len(valid_preds)
    epoch_results.append((avg_train_loss, train_accuracy, valid_accuracy))
print("\n=== 학습결과 ===")
for j, (loss, t_acc, v_acc) in enumerate(epoch_results, start=1):
    # [변경] 마지막 항목은 loss 가 아니라 accuracy 라 문구 수정
    print(f"Epoch: {j}, Train loss: {loss:.4f}, Train accuracy: {t_acc:.4f}, Validation accuracy: {v_acc:.4f}")

print("\n === 모델 저장===")
save_path = "deberta-v3-base-review"   # [변경]
model.cpu()
for param in model.parameters():
    if not param.is_contiguous:
        param.data = param.data.contiguous()
model.save_pretrained(save_path, '.pt')
tokenizer.save_pretrained(save_path)   # [변경] 추론 때 같은 토크나이저를 쓰려면 함께 저장해야 한다
print("\n=== 종료 ===")
