# Влияние одиночных правок по согласию моделей на точность распознавания формул CROHME

Исходник статьи для сборника НИТУ «МИСИС» находится в `article.tex`, рисунки — в `figures/`. Класс `misisarticle.cls` взят из шаблона Рината Садекова. Лицензия класса приведена в `LICENSE`. [Шаблон МИСИС](https://github.com/sadekovlar/misis-article-latex/tree/7b16e2c99fc8e0eab64be02f10fd2077c956dc6f)

## Полный эксперимент

Код в `nir_hmer/` готовит выборку CROHME, запускает CoMER, PosFormer и Uni-MuMER, сопоставляет сохранённые ответы по идентификаторам изображений и рассчитывает результаты статьи. Для исходной конфигурации нужен Mac с Apple Silicon и доступом к Metal. Использовался Python 3.12.14. Версии библиотек зафиксированы в файлах зависимостей.

В корне проекта создайте среду и установите зависимости.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r nir_hmer/requirements-mac-tested.txt
```

Для нового прогона нужны авторские репозитории CoMER и PosFormer. В указанных ревизиях хранятся использованные веса, а в репозитории CoMER также лежит `data.zip` с растрами CROHME.

```bash
mkdir -p third_party
git clone https://github.com/Green-Wood/CoMER.git third_party/CoMER
git -C third_party/CoMER checkout --detach ee15cdbe02467fd29f386fd554b4bc2185110fcc
git clone https://github.com/SJTU-DeepVisionLab/PosFormer.git third_party/PosFormer
git -C third_party/PosFormer checkout --detach 802019a0533639f3b0bf18d44e93be073945cac5
```

Для Uni-MuMER скачайте исходные веса и выполните однократную конвертацию в 4-битный формат MLX. Этот шаг можно пропустить, если в указанном каталоге уже есть готовая MLX-модель из исходного прогона. [Веса Uni-MuMER](https://huggingface.co/phxember/Uni-MuMER-Qwen2.5-VL-3B)

```bash
unimumer_snapshot=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "phxember/Uni-MuMER-Qwen2.5-VL-3B",
    revision="49f7579e9dd77d3a1cfd18af655b526fe7519e24",
    cache_dir="models/nir-hmer",
    allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
))
PY
)
python -m nir_hmer.convert_unimumer --source "$unimumer_snapshot" \
  --output-dir models/nir-hmer/Uni-MuMER-Qwen2.5-VL-3B-MLX-4bit-v2
```

Запустите эксперимент из Терминала macOS.

```bash
python -m nir_hmer.full_experiment --output-dir runs/article_fresh
```

Команда проверяет архив и веса по контрольным суммам. Затем она восстанавливает те же 200 изображений каждого года и сверяет их с выборкой статьи. CoMER и PosFormer запускаются на CPU с четырьмя потоками, Uni-MuMER работает через Metal. Журналы по моделям сохраняются в `runs/article_fresh/predictions/`, итоговые метрики и результаты трёх правил правки — в `runs/article_fresh/article_results.json`.

- `--assets-dir PATH` указывает на уже подготовленный каталог, содержащий `third_party/` и `models/`.
- `--prepare-only` останавливает прогон после проверки выборки. Для продолжения используется та же папка с флагом `--resume`.
- `--resume` продолжает прерванный прогон при совпадении конфигурации и уже записанных ответов.

Готовые журналы можно оценить отдельно. В указанной папке должны лежать журналы `comer.jsonl`, `posformer.jsonl`, `unimumer.jsonl` и их метаданные и маркеры завершения.

```bash
python -m nir_hmer.article_results --run-dir runs/article_fresh/predictions
```

## Пересчёт по сохранённым ответам

Из корня репозитория запустите:

```bash
python3 reproduce.py
```

Скрипт на Python пересчитывает точность моделей, различия с эталоном и результаты трёх правил согласия на 400 записях. Он проверяет контрольную сумму входного файла и по каждому изображению заново выбирает ответ по правилам из статьи. Для основного пересчёта достаточно стандартной библиотеки Python. Точность до правки составляет 305 из 400, после одиночной замены — 300 из 400. Среди 43 ошибок с правильной альтернативой исправлены 9.

Флаг `--json` выводит числовые результаты по моделям, годам и вариантам правила. Для воспроизведения 95%-ных парных интервалов нужен NumPy:

```bash
python3 -m pip install numpy
python3 reproduce.py --bootstrap --json
```

Бутстреп использует 2000 повторов с начальным значением 7. Выборка формируется внутри каждого года с общими индексами для всех трёх моделей.

## Исходные данные эксперимента

В `data/predictions.jsonl` находятся сохранённые ответы CoMER, PosFormer и Uni-MuMER на 200 изображениях CROHME 2016 и 200 изображениях CROHME 2019. Строка файла содержит идентификатор формулы, контрольную сумму входного изображения, эталонную транскрипцию и три ответа со статусами. Настройки моделей, ссылки на их исходный код, происхождение выборки и контрольные суммы записаны в `data/provenance.json`. Скрипт воспроизводит расчёты по этим сохранённым выходам. Для нового распознавания нужны исходные растры и модели.

В `data/glyph_regions.csv` приведена дополнительная разметка областей знаков для 25 формул с принятой одиночной правкой. Схема координат и статусы записей описаны в документации к данным. [Разметка и описание полей](data/README.md)

Растры и эталонные транскрипции взяты из архива CoMER. Примеры на первом рисунке используют три изображения из этого архива. Разметка и исходные изображения CROHME распространяются на условиях CC BY-NC-SA 3.0. [CROHME 2016](https://tc11.cvc.uab.es/datasets/ICFHR-CROHME-2016_1) · [CROHME 2019](https://tc101-demo.github.io/datasets/ICDAR2019-CROHME-TDF_1/) · [Архив CoMER](https://github.com/Green-Wood/CoMER/blob/master/data.zip) · [Лицензия данных](https://creativecommons.org/licenses/by-nc-sa/3.0/)

## Сборка PDF

Для локальной сборки выполните `make article`. Нужен Tectonic. Готовый файл появится в `build/article.pdf`. В Overleaf установите `article.tex` как главный файл проекта и выберите XeLaTeX.

Для сборки в GitHub Actions разместите содержимое проекта в корне форка шаблона. После отправки коммита действие `Build` соберёт `article.tex` и приложит `article.pdf` к запуску. [Репозиторий статьи](https://github.com/canntbreathe/misis-article-latex)
