# Установка и запуск

Поддерживаются macOS (Apple Silicon и Intel) и Windows 10/11. Ядро работает на CPU; GPU нужна только для будущего ML-модуля (см. раздел «GPU»).

## 1. Вариант A (рекомендуется): Miniforge и conda

Conda ставит GDAL и Tesseract готовыми пакетами, поэтому этот путь самый надёжный, особенно на Windows.

1. Установите [Miniforge](https://github.com/conda-forge/miniforge): на macOS с помощью `brew install --cask miniforge` или установщика с сайта, на Windows — установщик `.exe`, затем используйте Miniforge Prompt.
2. Создайте окружение в каталоге репозитория:

```bash
conda env create -f environment.yml
```

```bash
conda activate oldmap2vec
```

```bash
pip install -e ".[dev,gui]"
```

## 2. Вариант B: Python и venv

Нужен Python 3.10 или новее. Колёса rasterio и pyogrio уже содержат GDAL.

macOS:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e ".[dev,gui]"
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -e ".[dev,gui]"
```

Если PowerShell запрещает запуск скриптов, выполните `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 3. Tesseract с русским языком

Нужен для OCR подписей и зарамочного текста. В варианте A Tesseract уже стоит, но язык `rus` может потребоваться добавить.

**macOS:**

```bash
brew install tesseract tesseract-lang
```

Либо только русский язык: скачайте `rus.traineddata` из репозитория [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) и положите в каталог данных Tesseract (его путь показывает `tesseract --list-langs`, обычно `/opt/homebrew/share/tessdata` на Apple Silicon и `/usr/local/share/tessdata` на Intel).

**Windows:** скачайте установщик сборки UB Mannheim ([github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)). В списке языков отметьте **Russian**. Добавьте каталог установки (по умолчанию `C:\Program Files\Tesseract-OCR`) в `PATH`: в PowerShell для текущего сеанса

```powershell
$env:Path += ";C:\Program Files\Tesseract-OCR"
```

Для постоянной настройки добавьте путь в системные переменные среды и откройте новый терминал.

Проверка:

```bash
tesseract --list-langs
```

В списке должен быть `rus`.

## 4. Проверка установки

```bash
oldmap2vec --help
```

```bash
pytest -q -m "not realdata"
```

Тесты, которым нужны GDAL или Tesseract, помечены маркерами `geo` и `ocr`; без соответствующих зависимостей их можно пропустить, например `pytest -q -m "not realdata and not ocr"`.

## 5. Первый запуск

Конвейер на образце из репозитория:

```bash
oldmap2vec run samples/landuse_karkaraly_1899.png work/k
```

Результат лежит в `work/k/07_result/` (основной файл `result.gpkg`, рядом HTML-отчёт QA). Графический интерфейс:

```bash
oldmap2vec gui
```

Он открывается в браузере и работает локально, без выхода в интернет.

## 6. GPU (NVIDIA RTX, опционально)

Основной конвейер работает на CPU. GPU понадобится для будущего ML-модуля (extras `[ml]`: PyTorch, SAM2, U-Net), см. [ROADMAP.md](ROADMAP.md).

Для Windows с видеокартой NVIDIA:

1. Обновите драйвер NVIDIA (CUDA Toolkit ставить отдельно не нужно, нужные библиотеки идут в составе PyTorch).
2. Установите PyTorch с CUDA. Актуальную команду выберите на [pytorch.org](https://pytorch.org/get-started/locally/); для CUDA 12.1 или 12.4 она выглядит так (в активном окружении):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Для CUDA 12.1 замените `cu124` на `cu121`.

3. Установите остальное:

```powershell
pip install -e ".[ml]"
```

4. Проверьте, что GPU видна:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

Ожидается `True` и версия CUDA. На macOS PyTorch использует Apple GPU через `mps`; проверка: `python -c "import torch; print(torch.backends.mps.is_available())"`.

## Частые проблемы

- **GDAL на Windows.** Ошибки сборки или импорта rasterio/pyogrio при установке через pip: используйте вариант A (conda-forge). Не смешивайте несколько GDAL в одном окружении.
- **`TesseractNotFoundError` или «tesseract is not installed».** Tesseract не в `PATH`. Проверьте `tesseract --version` в том же терминале, где запускаете `oldmap2vec`; после правки `PATH` откройте новый терминал.
- **Нет языка `rus`.** `tesseract --list-langs` не показывает `rus`: доустановите язык (см. раздел 3).
- **Нехватка памяти на больших сканах.** Сканы в сотни мегапикселей (например, 185 Мпикс) могут занимать несколько гигабайт ОЗУ. Закройте другие программы и запускайте конвейер на одном листе за раз. Тайловая обработка запланирована ([ROADMAP.md](ROADMAP.md)).
- **`oldmap2vec gui` ругается на отсутствие модулей.** Установите extras `gui`: `pip install -e ".[gui]"`.
