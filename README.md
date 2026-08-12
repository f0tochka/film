Проект: оживление фотографий -> видео

Описание
--------
Скрипт process_photos.py последовательно проходит по фотографиям в папке input, обрабатывает каждую и делает 3-секундное видео. Итог — отдельные видео в output/videos и склеенный файл output/all_videos_concatenated.mp4.

Что выполняется для каждой фотографии
-----------------------------------
1) Обрезка: пытаемся найти прямоугольную фотографию в кадре (контур) и проперспективно выровнять. Если не находим — центр-кроп.
2) Колоризация: если фото ч/б — пробуем внешний colorize_cmd (если задан в конфиге), иначе простая внутренняя колоризация (хуже, но работает оффлайн).
3) Генерация промта: PromptManager формирует промт для модели. Если задан ollama_cmd в config, он будет запущен для «утончения» промта; иначе используется локальный шаблон, который сохраняет предыдущие промты в prompt_state.json для согласованности стиля.
4) Анимация: если задан kandinsky_cmd+kandinsky_model — запускается внешний генератор видео. Иначе применяется встроенный Ken Burns эффект (pan+zoom + лёгкая цветовая динамика) и создаётся 3-секундное MP4.
5) Сохранение видео в output/videos.

По завершении всех фотографий все видео склеиваются в один итоговый файл.

Установка
---------
1) Создать виртуальное окружение и установить зависимости:

python -m venv .venv
source .venv/bin/activate  # или .venv\Scripts\activate на Windows
pip install -r requirements.txt

2) Скопировать пример конфига:

cp config.yaml.example config.yaml

3) Отредактировать config.yaml по необходимости. Особое внимание на поля:
 - input_dir, output_dir
 - ollama_cmd (если хотите использовать локальную ollama для генерации/утончения промтов)
 - kandinsky_cmd (если хотите использовать Kandinsky 5.0 Video Lite локально)
 - colorize_cmd (если есть локальная утилита для колоризации)

Примеры шаблонов команд в config.yaml.example.

Запуск
------
Поместите все входные фотографии в папку, указанную в input_dir (по умолчанию ./input). Затем:

python process_photos.py --config config.yaml

После выполнения в ./output/videos появятся отдельные mp4, а итоговый файл ./output/all_videos_concatenated.mp4 — склеенный результат.

Замечания и подсказки
---------------------
- Скрипт пытается работать оффлайн без внешних моделей, но качество колоризации/анимации будет уступать специализированным моделям.
- Для интеграции с ollama/kandinsky укажите в config соответствующие командные шаблоны. Скрипт подставит параметры: {model}, {prompt}, {image}, {output}.
- Для конкатенации используется moviepy (если установлен) или fallback через ffmpeg. Для ffmpeg нужен установленный системный ffmpeg.

Если нужно — могу подключить конкретные команды для ollama и Kandinsky 5.0 Video Lite после того, как вы уточните, как они доступны локально (CLI шаблон или HTTP API).

Интеграция Ollama (HTTP) и локальная подпись (BLIP)
--------------------------------------------------

1) Ollama (быстрое руководство)
 - Установка: на macOS можно установить через Homebrew (если доступно) или скачать с официального сайта Ollama и следовать инструкциям. Пример (если у вас Homebrew):
     brew install ollama
   Если команда отличается — используйте официальный инсталлятор Ollama.
 - Загрузка модели (пример):
     ollama pull <model-name>
   (замените <model-name> на модель, которую хотите использовать). Проверьте список доступных моделей в документации Ollama или на их hub.
 - Запуск HTTP сервера (пример):
     ollama serve
   По умолчанию сервис слушает на http://localhost:11434 — проверьте вывод команды или документацию. После запуска можно делать HTTP-запросы к этому адресу.

2) Рекомендации по выбору модели при ваших ресурсах (6GB VRAM, 16GB RAM)
 - Визионно-языковые большие модели (Qwen-VL большие версии) потребуют значительно больше видеопамяти и, вероятно, не поместятся в 6GB VRAM.
 - Рекомендация: использовать локальную лёгкую систему извлечения описания изображения (captioner, например BLIP) на CPU, а затем отправлять этот текст + контекст в текстовую модель в Ollama для "утончения" промта.
   Преимущества: вы получаете содержательный, image-aware промт, но сами тяжёлые визуальные модели не нужно держать в GPU.
 - В Ollama можно использовать компактную/квантизированную текстовую модель (модели 7B или меньше, если доступны и квантизированы) либо запускать модель на CPU (медленнее, но рабоче).
 - Подход, который реализован в этом проекте: при включении use_blip = true скрипт сгенерирует описание изображения локально (BLIP), затем отправит это описание в Ollama HTTP API (если use_ollama_http = true) для получения окончательного художественного промта.

3) BLIP (локальный captioner)
 - Если хотите использовать BLIP, установите зависимости из requirements.txt: добавлены пакеты transformers и torch. На слабых машинах BLIP будет работать на CPU; генерация подписи занимает секунды—минуты, но не часы.
 - В config.yaml установите use_blip: true и при необходимости укажите blip_model_name (по умолчанию Salesforce/blip-image-captioning-base).

4) Настройка в config.yaml
 - Для HTTP интеграции установите use_ollama_http: true и укажите ollama_server_url и ollama_model.
 - Пример:
     use_ollama_http: true
     ollama_server_url: "http://localhost:11434"
     ollama_model: "qwen-2.5:7b"

Особенности работы с qwen 2.5:7b (ollama)
 - Вы указали, что будете использовать "qwen 2.5:7b". Приведём конкретные рекомендации:
   1) Подготовка модели в Ollama:
       ollama pull qwen-2.5:7b
      (команда может отличаться в зависимости от того, как Ollama на вашей системе именует модели — проверьте вывод `ollama list` после pull)
   2) Память и производительность:
      - 7B модель может быть тяжёлой для 6GB VRAM; если модель не помещается на GPU, можно запускать её в Ollama на CPU (медленнее) или использовать квантизованную версию, если Ollama/модель её поддерживает.
      - Рекомендация: сначала запустить модель и протестировать простой запрос через HTTP (см. пример ниже). Если видны ошибки OOM, переключитесь на CPU-режим или используйте квантизацию/меньшую модель.
   3) Пример pull + serve (на машине с Ollama):
       ollama pull qwen-2.5:7b
       ollama serve

Пример вызова Ollama HTTP (curl)
 - Пример POST-запроса к Ollama HTTP API (адрес и формат могут отличаться в зависимости от версии Ollama):
   curl -X POST "http://localhost:11434/api/generate" \
     -H "Content-Type: application/json" \
     -d '{"model":"qwen-2.5:7b", "prompt":"Сделай короткий художественный промт: оживи фотографию ..."}'

 - Пример на Python (requests) — используется в process_photos.py:
   import requests
   resp = requests.post("http://localhost:11434/api/generate", json={"model":"qwen-2.5:7b", "prompt": prompt}, timeout=60)
   print(resp.text or resp.json())

Если хотите, могу автоматически обновить ваш config.yaml (создать config.yaml из config.yaml.example) или добавить пример скрипта для тестового запроса к qwen-2.5:7b. Также могу добавить в pipeline опцию, чтобы при use_ollama_http=True сначала пробовать короткий тест-запрос и падать с ясной ошибкой, если модель недоступна. Скажите, делать ли автоматический тест во время запуска pipeline?
Что сделать дальше?
 - Могу сейчас подготовить и внести в репозиторий окончательные изменения для вызова Ollama по HTTP (готово частично) и добавить инструкции по установке Ollama + примерные curl/python запросы. Хотите, чтобы продолжил и добавил развёрнутую инструкцию по установке Ollama + автоматизацию скачивания модели?

Kandinsky 5.0 Video Lite — руководство по использованию на другой машине
---------------------------------------------------------------------
Ниже — практическое руководство по развёртыванию Kandinsky 5.0 Video Lite (или аналогичной video-ветки Kandinsky) на отдельной, более мощной машине, а также рекомендации по рабочему процессу для интеграции с этим проектом.

Коротко: почему запускать Kandinsky на отдельной машине
- Генерация видео diffusion-подходами требует много GPU-памяти и времени; часто выгодно подготовить данные (processed images + prompts) на лёгкой машине, перенести на мощную и запустить генерацию там, затем вернуть результаты.

Требования на машине, где будет запуск Kandinsky
- GPU: NVIDIA с поддерживаемой версией CUDA (чем больше VRAM — тем лучше). Для комфортной генерации видео 8–16+ GB VRAM рекомендуется; для высоких разрешений и частот лучше ≥24 GB.
- Драйверы NVIDIA и подходящая версия CUDA, соответствующая версии PyTorch, установленной далее.
- Python 3.8+ (рекомендуется 3.9/3.10).
- Git, ffmpeg, git-lfs (если веса моделей хранятся с LFS).

Установка (общий порядок)
1) Клонирование репозитория Kandinsky (официальный репозиторий Sber или форк):
   git clone <KANDINSKY_REPO_URL>
   cd <kandinsky_repo>
2) Создать виртуальное окружение и активировать его:
   python -m venv .venv
   source .venv/bin/activate
3) Установить PyTorch — используйте https://pytorch.org "Get Started" чтобы получить команду для вашей ОС и CUDA. Примеры (требуется адаптация под вашу CUDA):
   - CUDA 11.8 пример:
       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   - CPU-only (медленнее, но проще):
       pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ВАЖНО: используйте команду с официального сайта PyTorch чтобы подобрать соответствующую версию CUDA.
4) Установить остальные зависимости репозитория Kandinsky:
   pip install -r requirements.txt
   (или используйте инструкции внутри репозитория — некоторые проекты содержат дополнительные скрипты установки).
5) Скачать веса/модели (если требуется):
   - Если репозиторий использует git-lfs, выполните: git lfs install && git lfs pull
   - Иначе следуйте инструкциям репозитория для скачивания весов.

Примерный способ запуска генерации (общая схема)
- Конкретные опции и скрипты зависят от репозитория. Обычно есть скрипт (например generate_video.py или launch.py) или интерфейс, принимающий:
   --prompt "..."
   --init-image path/to/image.jpg (если используется условная генерация)
   --out path/to/out.mp4
   --frames N  # количество ключевых кадров или желаемые кадры
   --seed 123
   --width/--height
   --fps 30

Пример (шаблонный) CLI для config (подставлять в config.yaml как kandinsky_cmd):
kandinsky_cmd: "python generate_video.py --model {model} --prompt \"{prompt}\" --init-image {image} --out {output} --fps {fps} --duration {duration}"

Замечание: приведённая команда — шаблонный пример. В конкретном репозитории параметры могут отличаться по именам и набору опций.

Рекомендуемый рабочий процесс (стабильность + экономия ресурсов)
1) На вашей основной машине (где лежит этот проект):
   - Запустить process_photos.py чтобы получить processed images и получить промты (use_blip и/или use_ollama_http = true для image-aware промтов).
   - Для каждого processed image сохранить JSON с метаданными: prompt, seed (если надо), желаемое разрешение, fps/duration. (Пример ниже — как это сделать вручную или скриптом.)
2) Упаковать папку export_for_kandinsky/ со структурой:
   export_for_kandinsky/
     images/
       photo1_processed.jpg
       photo2_processed.jpg
     prompts/
       photo1_processed.json   # {"prompt": "...", "seed":..., "fps":30, "duration":3}
       photo2_processed.json
3) Передать export_for_kandinsky/ на машину с Kandinsky (scp/rsync):
   rsync -avz export_for_kandinsky/ user@remote:/path/to/workdir/
   или
   scp -r export_for_kandinsky user@remote:/path/to/workdir/
4) На машине Kandinsky выполнить генерацию по каждому JSON (примерный loop):
   for json in prompts/*.json; do
     name=$(basename "$json" .json)
     prompt=$(jq -r .prompt "$json")
     # пример вызова скрипта, адаптируйте под ваш генератор
     python generate_video.py --model <model> --prompt "$prompt" --init-image images/${name}.jpg --out outputs/${name}.mp4 --fps 30 --duration 3
   done
5) Если генерация выдаёт кадры (frames/) вместо mp4, можно интерполировать и собрать в mp4:
   - Интерполяция (RIFE): клонируйте соответствующий репозиторий RIFE и выполните python inference.py для увеличения fps.
   - Сборка в mp4: ffmpeg -framerate 30 -i frame_%05d.png -c:v libx264 -pix_fmt yuv420p out.mp4
6) Скопировать результаты обратно:
   rsync -avz user@remote:/path/to/workdir/outputs/ ./output/videos/

Пример простого Python-скрипта для упаковки (создаёт export_for_kandinsky)
```python
# pack_for_kandinsky.py (пример, запуск в корне проекта)
import json
from pathlib import Path

proc = Path('processed')
export = Path('export_for_kandinsky')
export_images = export / 'images'
export_prompts = export / 'prompts'
export_images.mkdir(parents=True, exist_ok=True)
export_prompts.mkdir(parents=True, exist_ok=True)

for img in proc.glob('*_processed.jpg'):
    name = img.stem
    # здесь берём prompt из prompt_state.json или генерируем шаблон
    prompt = f"Revive and animate {name} — warm vintage tones, cinematic lighting."
    # записать изображение
    dest = export_images / img.name
    dest.write_bytes(img.read_bytes())
    # записать json
    meta = {'prompt': prompt, 'seed': 42, 'fps': 30, 'duration': 3}
    (export_prompts / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False))
print('Packed to', export)
```
(Этот скрипт — пример. Лучше подставлять реальные промты, которые уже хранятся в prompt_state.json.)

Генерация ключевых кадров + интерполяция (рекомендованный вариант)
- Генерируйте небольшое число качественных ключевых кадров (например, 8–16) с Kandinsky, затем используйте RIFE/DAIN или другой frame-interpolation метод, чтобы получить плавные 30/60 fps. Это быстрее и дешевле, чем генерировать все кадры через diffusion.
- Интерполяция (пример с RIFE): клонировать репозиторий RIFE, установить зависимости и выполнить inference для папки с ключевыми кадрами. RIFE выдаст дополнительные промежуточные кадры.

Примерный pipeline сборки финального видео из кадров:
  # interpolate -> получаем sequence_00000.png ... sequence_00NN.png
  ffmpeg -framerate 30 -i sequence_%05d.png -c:v libx264 -pix_fmt yuv420p final.mp4

Параметры и оптимизация
- Разрешение: уменьшайте разрешение (например 720p вместо 1080p), чтобы сократить скорость генерации и требование к VRAM.
- Batch/seed: зафиксируйте seed для воспроизводимости. Одну и ту же seed + style использовать для всех фото, если хотите единый художественный язык.
- FP16/half precision: если репозиторий поддерживает mixed precision, включайте её для экономии памяти и ускорения.

Шаблон kandinsky_cmd для config.yaml
- После того как на машинe Kandinsky настроен скрипт generate_video.py или аналог, можно в config.yaml указать шаблон:
  kandinsky_cmd: "ssh user@remote 'cd /path/to/kandinsky && python generate_video.py --model {model} --prompt \"{prompt}\" --init-image {image} --out {output} --fps {fps} --duration {duration}'"
- Или, если Kandinsky на той же машине:
  kandinsky_cmd: "python generate_video.py --model {model} --prompt \"{prompt}\" --init-image {image} --out {output} --fps {fps} --duration {duration}"

Безопасность, лицензии и ответственность
- Соблюдайте лицензионные ограничения используемых моделей и репозиториев. Некоторые модели/веса могут требовать регистрации или иметь коммерческие ограничения.

Заключение
----------
Этот README дал практическое руководство по тому, как подготовить данные на лёгкой машине, перенести их на мощную машину с Kandinsky 5.0 Video Lite, сгенерировать видео и вернуть результаты обратно в проект. Если хотите, могу:
- добавить в репозиторий готовый pack_for_kandinsky.py (реализовать надёжный экспорт промтов из prompt_state.json),
- подготовить пример генератора/скрипта для Kandinsky (generate_video.py) с шаблоном вызова, который точно будет работать с выбранным вами репозиторием Kandinsky,
- написать подробную пошаговую инструкцию по установке PyTorch + CUDA под вашу конкретную ОС и GPU.

Скажите, какой из трёх пунктов сделать следующим: добавить pack_for_kandinsky.py, подготовить пример generate_video.py для выбранного репозитория Kandinsky, или подробно расписать установку PyTorch+CUDA для вашей удалённой машины?"}