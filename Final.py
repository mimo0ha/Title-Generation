import torch
import transformers
import datasets
import accelerate
import sklearn
import evaluate
import pandas as pd
from datasets import Dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from transformers import TrainerCallback
import time

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
else:
    print("No graphics card activated.")


model_name = "t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

file_path = 'final.xlsx'  
df = pd.read_excel(file_path)
df = df[['Abstract', 'Title']]
print(f"Num = {len(df)}")
print(df.head())


dataset = Dataset.from_pandas(df)
dataset = dataset.train_test_split(test_size=0.1, seed=42)  

max_input_length = 256
max_target_length = 32

def preprocess_function(examples):
    # Prepare the text in a summary format
    inputs = ["summarize: " + str(text) if text is not None else "" for text in examples['Abstract']]
    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding='max_length'
    )
    labels = tokenizer(
        [str(text) if text is not None else "" for text in examples['Title']],
        max_length=max_target_length,
        truncation=True,
        padding='max_length'
    )
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

tokenized_datasets = dataset.map(preprocess_function, batched=True)


class TimeTrackingCallback(TrainerCallback):
    def __init__(self):
        self.epoch_start_time = None
        self.start_time = None
        self.epoch_times = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        print("\n Run ")

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_start_time = time.time()
        print(f"\n Start Epoch {int(state.epoch + 1)}...")

    def on_epoch_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.epoch_start_time
        self.epoch_times.append(elapsed)
        avg_epoch = sum(self.epoch_times) / len(self.epoch_times)
        epochs_left = args.num_train_epochs - (state.epoch + 1)
        eta = avg_epoch * epochs_left
        total_elapsed = time.time() - self.start_time
        print(f" Over Epoch {int(state.epoch + 1)}in  {elapsed/60:.2f} ")
        print(f" Time elapsed since training started: {total_elapsed/60:.2f} min ")
        print(f" Expected remaining time: {eta/60:.2f} min ")

    def on_train_end(self, args, state, control, **kwargs):
        total_elapsed = time.time() - self.start_time
        print(f"\nTraining is over! Total time: {total_elapsed/60:.2f} min ({total_elapsed:.1f} second )")



training_args = Seq2SeqTrainingArguments(
    output_dir="./t5-title-gen",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=2,    
    per_device_eval_batch_size=2,
    weight_decay=0.01,
    num_train_epochs=3,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),   
    save_total_limit=2,
    logging_steps=200,
    push_to_hub=False,
)

time_callback = TimeTrackingCallback()

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['test'],
    tokenizer=tokenizer,
    callbacks=[time_callback],
)


trainer.train()


test_abstract = "This paper presents a novel approach "
inputs = tokenizer(
    "summarize: " + test_abstract,
    return_tensors="pt",
    max_length=256,
    truncation=True
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=32)
print("Suggested title:", tokenizer.decode(outputs[0], skip_special_tokens=True))


model.save_pretrained('./t5-title-model')
tokenizer.save_pretrained('./t5-title-model')
print(" The final model is saved in a folder t5-title-model")


rouge = evaluate.load("rouge")

test_dataset = tokenized_datasets['test']

if '__index_level_0__' in test_dataset.column_names:
    test_indices = test_dataset['__index_level_0__']
else:
    test_indices = list(range(len(test_dataset)))

test_df = df.iloc[test_indices]
input_abstracts = [str(x) if pd.notnull(x) else "" for x in test_df['Abstract'].tolist()]
target_titles   = [str(x) if pd.notnull(x) else "" for x in test_df['Title'].tolist()]

pred_titles = []
for abs_text in input_abstracts:
    abs_text = str(abs_text) if abs_text is not None else ""
    inputs = tokenizer(
        "summarize: " + abs_text,
        return_tensors="pt",
        max_length=256,
        truncation=True
    ).to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=32)
    pred_titles.append(tokenizer.decode(outputs[0], skip_special_tokens=True))

rouge_scores = rouge.compute(predictions=pred_titles, references=target_titles)
print("\n ROUGE results on each test group")
for k, v in rouge_scores.items():
    print(f"{k}: {v:.4f}")

print("\n Examples from the test set")
for i in range(5):
    print(f"\nSummary: {input_abstracts[i]}")
    print(f"Real title: {target_titles[i]}")
    print(f"Generated title:  {pred_titles[i]}")
