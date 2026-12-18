# SO-101 tool changer

Source [chaseab/so101-toolchanger](https://github.com/chaseab/so101-toolchanger/tree/350393134e7657b8f5ce370958373aeefc8d62f5), snapshot 350393134e7657b8f5ce370958373aeefc8d62f5.

Copyright (c) 2026 Chase Bonfiglio / Logic Frame Co. Upstream files are unchanged. The Python code is GPL-3.0-or-later. Original notices and licence texts are included here. This directory contains a source subset for the swap planner and the offline regression tests. No upstream meshes, alternate models, taught trajectories, personal calibrations or hardware setup files are needed.

## Что выполняется в проекте

Модуль `hand/toolchanger.py` использует `swap_routine.Swapper` для расчёта относительных траекторий взятия и возврата инструмента. Путь задаётся относительно дока в миллиметрах и градусах. Положение дока и обратная кинематика определяются сценой. Сигналы контакта, упора, веса и температуры в адаптере условные. Они нужны для прохождения ветвей алгоритма. Силу магнита и реальную фиксацию проверяют отдельно.

Для FR1 выполняется поиск механического упора. У отвёрток нет такого упора, поэтому используется проверка фазы заранее выставленного вала. Положение вала после реального закручивания нужно будет измерять. Перед следующим заходом привод возвращается к метке.

Виртуальный регистр FR1 принимает 17 для ограничения 0,05 Н·м. Физический код сохраняет нижнюю границу 20 и отклонит 17. Эту проблему ещё нужно решить на стенде. Угол и момент, используемые в этой симуляции, нельзя подавать на реальные приводы без калибровки.

## Проверка без оборудования из корня проекта

```sh
python3 -m unittest discover -s tests -p test_swap.py
(cd vendor/toolchanger/swap && TC_FAKE_BUS=1 python3 -m unittest test_real_io test_tool_session)
```

Первый набор проверяет адаптер. Второй запускает 22 исходных теста с имитацией сервоприводов. В их диагностике возможны сообщения об отсутствующем необязательном `splat.servo_profile` и предупреждения об открытых тестовых файлах. Оценивать итог нужно по результату unittest. Файлы `real_io.py` и `splat/sweep.py` включены исключительно как зависимости исходных тестов. Симулятор их не импортирует.

