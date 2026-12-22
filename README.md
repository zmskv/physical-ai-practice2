# Physical AI · Практика 2 — PandaPickCube

Манипулятор Franka Emika Panda учится захватывать куб и переносить его к цели в симуляторе MuJoCo Playground. Политика обучается методом PPO из библиотеки RSL-RL. В работе исследуется, как число итераций и веса награды влияют на результат.

**[Отчёт по практике](practice2.md)** · [Сводка обучения](practice2_results/training_summary.csv) · [Результаты 50 эпизодов](practice2_results/gpu_eval.csv)

## Результаты

Захват засчитывается, если центр куба хотя бы раз поднялся выше 20 см. Для успешного переноса в конце эпизода куб должен оказаться менее чем в 5 см от цели. **Success rate (SR)** — доля успешных переносов.

| Политика | Среды × итерации | Захваты | SR | Среднее расстояние до цели |
|---|---:|---:|---:|---:|
| `eval_full` · стандартные веса | 4096 × 1001 | 10/10 | **9/10** | 1,97 см |
| `eval_control` · стандартные веса | 512 × 30 | 0/10 | 0/10 | 37,99 см |
| `eval_box` · `box_target = 20` | 512 × 30 | 0/10 | 0/10 | 39,11 см |
| `eval_qpos` · `robot_target_qpos = 10` | 512 × 30 | 0/10 | 0/10 | 36,80 см |
| `eval_gripper` · `gripper_box = 2` | 512 × 30 | 0/10 | 0/10 | 39,52 см |

Все пять политик проверены при одинаковых начальных условиях с `seed` от 42 до 51. Среди коротких запусков наибольшую награду при обучении получила `eval_qpos`, но за десять попыток она ни разу не подняла куб. Для оценки переноса важно учитывать SR и конечное расстояние до цели.

В [журналах Colab](practice2_results/colab_training.csv) сокращение обучения с 1001 до 500 итераций уменьшило время на 49,0% и финальную награду на 20,3%. Сохранённый в репозитории чекпоинт `baseline` относится к запуску в Colab. Его награда составила 1410,93. Результат **9/10** в таблице относится к другому чекпоинту, `eval_full`.

## Проверка сохранённой модели на GPU

Понадобятся Bash, Docker с доступом к NVIDIA GPU и рабочая команда `nvidia-smi`. Из корня проекта соберите образ и откройте оболочку контейнера. Этот вариант запуска записывает видео без графического рабочего стола.

```bash
docker build -t pandapickcube-gpu -f environment/Dockerfile .
docker run --rm -it --gpus all --shm-size=2g \
  -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$PWD:/workspace" -w /workspace pandapickcube-gpu bash
```

Внутри контейнера проверьте доступность GPU для PyTorch и JAX, распакуйте [архив модели](checkpoints/baseline_final.zip) и запустите десять эпизодов.

```bash
python3 -c "import torch, jax; assert torch.cuda.is_available(); print(jax.devices('gpu'))"
python3 -m zipfile -e checkpoints/baseline_final.zip logs/baseline
python3 inference.py --device cuda:0 \
  --checkpoint logs/baseline/model_1000.pt \
  --episodes 10 --seed 42 --record logs/baseline/eval.mp4
```

[inference.py](inference.py) выводит число захватов, SR и среднюю награду. Видео сохраняется в `logs/baseline/eval.mp4`. При первом запуске MuJoCo Playground может потребоваться интернет для загрузки модели робота.

## Обучение с нуля

**В контейнере** запустите [train.py](train.py) с базовыми параметрами. Для нового запуска выделен каталог `logs/baseline_new/`, чтобы сохранить распакованный чекпоинт.

```bash
python3 train.py --device cuda:0 --exp_name baseline_new \
  --num_envs 4096 --max_iters 1001 --save_interval 50 --seed 1
```

**В Google Colab** откройте [train.ipynb](train.ipynb), выберите среду с GPU и выполните ячейки по порядку. Для сохранения результатов после завершения сессии подключите Google Drive и укажите папку на диске в `LOG_ROOT`.

## Где искать параметры и данные

| Файл | Содержимое |
|---|---|
| [config.py](config.py) | Название среды, архитектура актора и критика, настройка RSL-RL |
| [device_utils.py](device_utils.py) | Выбор устройства для PyTorch и настройка JAX |
| [training_summary.csv](practice2_results/training_summary.csv) | Веса награды, индексы итераций, метрики и длительность обучения в секундах |
| [gpu_eval.csv](practice2_results/gpu_eval.csv) | Награда, захват, успех и конечное расстояние в метрах для каждого эпизода |
| [gripper_pairs.csv](practice2_results/gripper_pairs.csv) | Сравнение расстояний в сантиметрах при весах `gripper_box` 4 и 2 для каждого `seed` |
