## Финальный проект курса

Реализация triton кернелей для квантизации весов в LLM и инференса квантизованной модели

## Окружение

Для этого запуска Llama в BF16 нужна видеокарта NVIDIA архитектуры Ampere или новее (compute capability от 8.0). Для T4 можно было бы адаптировать код под FP16 и подобрать совместимые версии бибилиотек. Я сохранил BF16 по заданию.

В Yandex Cloud мне несколько недель не удавалось создать ВМ с A100, поэтому замеры я провёл на vast.ai. Я арендовал там контейнер, где docker in docker не поддерживается, и поэтому запускаю проект через виртуалную среду а не контейнер.

Поэтому приложил характеристики vm:

| Зависимость | Версия |
|---|---|
| ОС | Ubuntu 24.04.5 LTS, Linux 6.8.0-1073-gcp, x86_64 |
| GPU | NVIDIA A100-SXM4-40GB, compute capability 8.0 |
| Драйвер NVIDIA | 595.91.07 |
| CUDA | 13.2 в PyTorch, Toolkit 13.2.86 |
| Python | 3.12.16 |
| PyTorch / Triton | 2.14.1+cu132 / 3.8.0 |
| Transformers / Datasets | 4.57.6 / 4.4.2 |

Реализация INT4 и ядра Triton находятся в [src/int4.py](./src/int4.py). Проверки, бенчмарки, оценку модели и профлирование следует запускать как модули из папки проекта:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu132 torch==2.14.1+cu132
python -m pip install --no-cache-dir -r requirements.txt
```

## Память одной матрицы весов

Квантуем одну матрицу FP16 размером 2048 x 2048:

```bash
mkdir -p results/data
python -m scripts.measure_weight_memory > results/data/weight_memory.json
```

| Формат | Размер, B | Размер, MB | Сжатие |
|---|---:|---:|---:|
| FP16 | 8 388 608 | 8.389 | 1x |
| INT4, только веса | 2 097 152 | 2.097 | 4x |
| INT4, веса и FP16-шкалы | 2 162 688 | 2.163 | 3.879x |

## Профили памяти

Профили CUDA-памяти при батче 1 на входах из WikiText-2. Для INT4 размер групы 128:

```bash
for n in 128 512 2048; do
  python -m scripts.profile_memory --prompt-tokens "$n" --output-dir "results/memory_profiles/pickle/$n"
done
```

В BF16 входные эмбеддинги и LM head [используют общую матрицу весов](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/main/config.json#L31). При словаре 128256 и скрытой размерности 2048 она занимает 128 256 * 2048 * 2 = 525336576 B, ~ 0.53 GB.

В послденей колонке входные эмбеддинги и LM head используют общие INT4-веса. При lookup деквантуются строки входных токенов. В таблице и на подписанных графиках 1 GB = 10⁹ B. [Оригинальные снимки PyTorch](results/memory_profiles/raw_images).

| Промпт, токенов | BF16 | INT4 | INT4 + INT4-эмбеддинги |
|---:|:---:|:---:|:---:|
| 128 | [![BF16, 128 токенов](results/memory_profiles/final_images/128/memory_bf16_bs1.png)](results/memory_profiles/final_images/128/memory_bf16_bs1.png)<br>Пик 2.52 GB | [![INT4, 128 токенов](results/memory_profiles/final_images/128/memory_int4_bs1.png)](results/memory_profiles/final_images/128/memory_int4_bs1.png)<br>Пик 1.20 GB | [![INT4-эмбеддинги, 128 токенов](results/memory_profiles/final_images/128/memory_int4_embed_bs1.png)](results/memory_profiles/final_images/128/memory_int4_embed_bs1.png)<br>Пик 0.67 GB |
| 512 | [![BF16, 512 токенов](results/memory_profiles/final_images/512/memory_bf16_bs1.png)](results/memory_profiles/final_images/512/memory_bf16_bs1.png)<br>Пик 2.62 GB | [![INT4, 512 токенов](results/memory_profiles/final_images/512/memory_int4_bs1.png)](results/memory_profiles/final_images/512/memory_int4_bs1.png)<br>Пик 1.30 GB | [![INT4-эмбеддинги, 512 токенов](results/memory_profiles/final_images/512/memory_int4_embed_bs1.png)](results/memory_profiles/final_images/512/memory_int4_embed_bs1.png)<br>Пик 0.77 GB |
| 2048 | [![BF16, 2048 токенов](results/memory_profiles/final_images/2048/memory_bf16_bs1.png)](results/memory_profiles/final_images/2048/memory_bf16_bs1.png)<br>Пик 3.02 GB | [![INT4, 2048 токенов](results/memory_profiles/final_images/2048/memory_int4_bs1.png)](results/memory_profiles/final_images/2048/memory_int4_bs1.png)<br>Пик 1.70 GB | [![INT4-эмбеддинги, 2048 токенов](results/memory_profiles/final_images/2048/memory_int4_embed_bs1.png)](results/memory_profiles/final_images/2048/memory_int4_embed_bs1.png)<br>Пик 1.17 GB |

## Сравнение размеров групп:

Сравнить группы по памяти, перплексии и времени forward относительно BF16:

```bash
mkdir -p results/data
python -m scripts.evaluate --group-sizes 64 128 256 > results/data/wikitext2_group_sizes.json
python -m scripts.evaluate --group-size 64 --compare-embeddings > results/data/wikitext2_group64_embeddings.json
python -m scripts.evaluate --group-sizes 128 256 --quantize-embeddings > results/data/wikitext2_group128_256_embeddings.json
```

| Версия | Память модели, GB | Пик CUDA, GB | Перплексия по токенам | Forward, с (BF16 -> INT4) |
|---|---:|---:|---:|---:|
| BF16 | 2.47 | 2.63 | 26.63 | 84.41 |
| INT4, группа 64, BF16-эмбеддинги | 1.18 (2.09x) | 1.34 (1.97x) | 32.28 | 84.41 -> 114.59 (1.36x) |
| INT4, группа 64, INT4-эмбеддинги | 0.66 (3.76x) | 0.81 (3.24x) | 32.60 | 80.39 -> 108.30 (1.35x) |
| INT4, группа 128, BF16-эмбеддинги | 1.16 (2.13x) | 1.32 (1.99x) | 33.45 | 84.41 -> 112.84 (1.34x) |
| INT4, группа 128, INT4-эмбеддинги | 0.64 (3.88x) | 0.79 (3.32x) | 33.70 | 79.48 -> 109.47 (1.38x) |
| INT4, группа 256, BF16-эмбеддинги | 1.15 (2.14x) | 1.31 (2.01x) | 36.66 | 84.41 -> 114.05 (1.35x) |
| INT4, группа 256, INT4-эмбеддинги | 0.63 (3.94x) | 0.78 (3.36x) | 36.11 | 79.48 -> 109.16 (1.37x) |

## Сравнение скорости BF16 и INT4

Сравнть X16 @ W4T и X16 @ W16T на A100. Размеры весов взяты из Llama‑3.2‑1B‑Instruct:

```bash
mkdir -p results/data
python -m scripts.check_int4
python -m scripts.benchmark > results/data/matmul.csv
```

В таблице время BF16 -> INT4 в ms:

| Слой и форма весов | 128 строк | 512 строк | 2048 строк |
|---|---:|---:|---:|
| q/o, 2 048 x 2 048 | 0.022 -> 0.042 | 0.036 -> 0.082 | 0.114 -> 0.232 |
| k/v, 512 x 2 048 | 0.016 -> 0.031 | 0.018 -> 0.042 | 0.036 -> 0.082 |
| gate/up, 8 192 x 2 048 | 0.055 -> 0.086 | 0.115 -> 0.235 | 0.278 -> 0.824 |
| down, 2 048 x 8 192 | 0.059 -> 0.146 | 0.095 -> 0.307 | 0.323 -> 0.900 |
| lm_head, 128 256 x 2 048 | 0.463 -> 0.845 | 1.105 -> 3.248 | 4.395 -> 12.886 |

INT4 медленне в 1.56 – 3.22 раза.

## Генерация 1024 новых токенов

bs 1, 1024 новых токена:

```bash
python -m scripts.benchmark_generation --prompt-tokens 128 512 2048 --new-tokens 1024 --batch-sizes 1 --warmup-tokens 16 > results/data/decode_wikitext.json
```

| Промпт, токенов | Prefill, BF16 -> INT4 | TPOT, BF16 -> INT4 ms | E2E, BF16 -> INT4 |
|---:|---:|---:|---:|
| 128 | 18.99 -> 27.85 ms (**1.47x**) | 17.43 -> 26.96 (**1.55x**) | 17.85 -> 27.61 с (**1.55x**) |
| 512 | 18.18 -> 27.97 ms (**1.54x**) | 17.08 -> 26.48 (**1.55x**) | 17.49 -> 27.12 с (**1.55x**) |
| 2048 | 38.35 -> 74.54 ms (**1.94x**) | 16.68 -> 25.80 (**1.55x**) | 17.10 -> 26.47 с (**1.55x**) |

## Генерация 16 новых токенов

bs 1, 16 новх токенов:

```bash
python -m scripts.benchmark_generation --prompt-tokens 128 512 2048 --new-tokens 16 --batch-sizes 1 --warmup-tokens 16 > results/data/generation_long_prefill.json
```

| Промпт, токенов | Prefill, BF16 -> INT4 | TPOT, BF16 -> INT4 ms | E2E, BF16 -> INT4 |
|---:|---:|---:|---:|
| 128 | 18.15 -> 27.69 ms (**1.53x**) | 16.56 -> 26.48 (**1.60x**) | 0.27 -> 0.43 с (**1.60x**) |
| 512 | 18.92 -> 29.54 ms (**1.56x**) | 17.37 -> 29.33 (**1.69x**) | 0.28 -> 0.47 с (**1.68x**) |
| 2048 | 30.90 -> 63.29 ms (**2.05x**) | 15.50 -> 23.59 (**1.52x**) | 0.26 -> 0.42 с (**1.58x**) |
