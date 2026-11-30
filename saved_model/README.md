# saved_model/

Сюда кладутся веса дообученной BERT и токенизатор (результат `ml/notebooks/BERT_finetune_colab.ipynb`
или `ml/train_bert.py`). Ожидаемые файлы:

```
config.json  model.safetensors  tokenizer.json  tokenizer_config.json  vocab.txt  special_tokens_map.json
```

Если папка пустая, сервер автоматически работает на бейзлайне TF-IDF + LogReg.
