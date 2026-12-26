# Аспектный анализ тональности отзывов интернет-магазина с выявлением ключевых тем

Проект для конкурса **«Большие вызовы»** (автоматический запуск на **Kaggle GPU** через **GitHub Actions**).

## Автозапуск на Kaggle GPU

При каждом коммите в `main` workflow `.github/workflows/run-kaggle.yml` автоматически отправляет ноутбук `kaggle/main.ipynb` на выполнение в Kaggle (`NvidiaTeslaT4`) с подключённым датасетом `vladkapitsa/wb-review-dataset-russian-ecommerce-sentiment`.

### Одноразовая настройка секретов в GitHub
1. В Kaggle: **Settings → API → Create New Token** (скачается `kaggle.json`).
2. В этом репозитории: **Settings → Secrets and variables → Actions → New repository secret**:
   - `KAGGLE_USERNAME` — твой username из `kaggle.json`
   - `KAGGLE_KEY` — твой key из `kaggle.json`
