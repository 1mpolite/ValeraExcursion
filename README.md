# ValeraExcursion

Валера — голосовой экскурсовод с жестикуляцией Unitree H1. В этом репозитории четыре каталога с исходниками.

| Каталог | Содержимое |
| --- | --- |
| [VALERA_PROJECT](VALERA_PROJECT/) | Разговор, распознавание, Fish Speech, база знаний, синхронизация жестов и исполнитель H1 |
| [ProAct](ProAct/) | Генерация жестикуляции по озвучке |
| [unitree_mujoco](unitree_mujoco/) | Модель H1 для MuJoCo |
| [unitree_rl_mjlab](unitree_rl_mjlab/) | Среды обучения и локальная адаптация для H1 |

Порядок запуска Валеры, моста ProAct и физического H1 приведён в [инструкции по жестам](VALERA_PROJECT/h1_gestures/README.md#живые-жесты-proact-на-физическом-h1). Команды для MSI1 предполагают размещение рабочей копии в `~/ValeraProject`. Для установки в этот каталог на новом компьютере клонируйте репозиторий командой `git clone https://github.com/1mpolite/ValeraExcursion.git ~/ValeraProject`.

В новом клоне окружения, веса и локальные настройки готовятся по [инструкции Валеры](VALERA_PROJECT/README.md) и [инструкции ProAct](ProAct/docs/guides/setup.md). В репозитории находятся голосовой профиль Валеры, образец для Fish Speech, рабочий документ базы знаний и модель H1 для переноса поз. Журналы разговоров, учётные данные, кэши и скачанные модели хранятся на машине оператора.

При первом развёртывании скопируйте `searxng-settings.example.yml` в `VALERA_PROJECT/WebRAgent/searxng/settings.yml` и замените `REPLACE_WITH_RANDOM_SECRET` собственным случайным ключом. Для H1 после загрузки зависимостей ProAct укажите `VALERA_H1_SCENE="$PWD/data/robots/h1/scene.xml"` в локальном `ProAct/.env` из каталога ProAct.
