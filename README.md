# pam_faceid

`pam_faceid` — PAM-модуль биометрической аутентификации по лицу для Arch Linux. Модуль использует OpenCV YuNet для детекции лица и SFace для генерации и сравнения embedding-векторов. Камера открывается через V4L2 (`/dev/video*`), по умолчанию в режиме `auto` сначала пробуются IR-узлы, затем обычные RGB-камеры.

Модуль возвращает `PAM_SUCCESS` только после подтверждения лица на нескольких последовательных кадрах. При отсутствии шаблона, камеры, таймаута или неудачного распознавания управление передаётся следующему PAM-модулю, поэтому вход по паролю продолжает работать.

## Состав проекта

* `src/face_engine.*` — V4L2/OpenCV, автопоиск камеры, детекция, контроль качества, embedding, сравнение.
* `src/storage.*` — защищённое хранение шаблонов с `O_NOFOLLOW`, `openat`, проверкой `fstat`, CRC32 и версией формата.
* `src/pam_faceid.cpp` — PAM-модуль `pam_faceid.so`.
* `src/cli_main.cpp` — `faceid-ctl` и `faceid-enroll`.
* `scripts/download-models.sh` — загрузка YuNet и SFace в `/usr/share/pam-faceid/models`.
* `examples/pam.d/sudo` — пример PAM-конфигурации.
* `PKGBUILD` — упаковка для Arch Linux.

## Зависимости

```bash
sudo pacman -S --needed base-devel cmake pkgconf opencv pam curl

```

Поддерживаются OpenCV 4.5+ и OpenCV 5.x. В актуальном Arch Linux пакет `opencv` уже имеет версию 5.x.

Модели:

* `face_detection_yunet_2023mar.onnx`
* `face_recognition_sface_2021dec.onnx`

Они загружаются из OpenCV Zoo. Лицензии моделей определяются их авторами в репозитории OpenCV Zoo.

## Сборка и установка

### Вариант 1: локальная сборка

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr
cmake --build build -j"$(nproc)"
sudo cmake --install build
sudo /usr/share/pam-faceid/scripts/download-models.sh

```

После установки:

* `/usr/lib/security/pam_faceid.so`
* `/usr/bin/faceid-ctl`
* `/usr/bin/faceid-enroll`
* `/usr/share/pam-faceid/models/*.onnx`
* `/usr/share/doc/pam-faceid/README.md`

### Вариант 2: PKGBUILD

```bash
makepkg -si

```

PKGBUILD загружает модели во время сборки и устанавливает их вместе с пакетом.

## Регистрация шаблона

Утилита запускается от root. Для регистрации текущего пользователя:

```bash
sudo faceid-ctl enroll --user "$USER" --device auto --samples 8 --timeout-ms 20000

```

`faceid-enroll` — это то же самое приложение с командой `enroll` по умолчанию:

```bash
sudo faceid-enroll --user "$USER"

```

Во время регистрации:

* камера должна видеть ровно одно лицо;
* лицо должно быть достаточного размера, без сильного размытия и наклона;
* нужно собрать заданное количество валидных кадров;
* кадры с резкими отличиями embedding отбрасываются.

Шаблон сохраняется в `/var/lib/pam-faceid/<username>.bin` с правами `0600`, владельцем `root:root`, каталог имеет права `0700`.

## Тестовая проверка без PAM

```bash
sudo faceid-ctl verify --user "$USER" --device auto --samples 3 --threshold 0.363 --timeout-ms 5000

```

Успешная проверка завершается кодом `0` и выводит лучшее косинусное сходство. Для диагностики:

```bash
sudo faceid-ctl verify --user "$USER" --debug

```

## Удаление шаблона

```bash
sudo faceid-ctl remove --user "$USER"

```

## Параметры PAM

Пример:

```pam
auth sufficient pam_faceid.so device=auto timeout_ms=3000 threshold=0.363 samples=3 debug

```

Поддерживаемые параметры:

* `device=auto|ir|rgb|/dev/videoX|<index>` — выбор камеры. `auto` сначала пробует IR-узлы, затем RGB. `ir` разрешает только IR-узлы, `rgb` отдаёт предпочтение обычным камерам.
* `timeout_ms=3000` — общий лимит сканирования, от `100` до `60000` мс.
* `threshold=0.363` — порог косинусного сходства SFace. Большее значение — строже.
* `samples=3` — количество последовательных подтверждённых кадров.
* `missing_template=ignore|fail` — поведение при отсутствии шаблона. `ignore` возвращает `PAM_IGNORE` и не мешает паролю; `fail` возвращает `PAM_AUTH_ERR`.
* `debug` — подробное логирование через `pam_syslog`.
* `models_dir=/usr/share/pam-faceid/models` — необязательное изменение каталога моделей.

По умолчанию:

* неизвестный пользователь -> `PAM_USER_UNKNOWN`;
* отсутствует шаблон -> `PAM_IGNORE`;
* ошибка чтения шаблона, камеры, таймаут, неудачное распознавание -> `PAM_AUTH_ERR`;
* успех -> `PAM_SUCCESS`.

## Безопасное подключение к PAM

Сначала откройте отдельную root-сессию и не закрывайте её до завершения тестов:

```bash
sudo -i

```

В другом терминале сделайте резервную копию:

```bash
sudo cp -a /etc/pam.d/sudo /root/sudo.pam.backup

```

Отредактируйте `/etc/pam.d/sudo`:

```bash
sudoedit /etc/pam.d/sudo

```

Добавьте строку перед `auth include system-auth`:

```pam
auth       sufficient   pam_faceid.so
auth       include      system-auth
account    include      system-auth
session    include      system-auth

```

Готовый пример находится в `examples/pam.d/sudo`.

Проверка в новом терминале:

```bash
sudo -k
sudo true

```

Ожидаемое поведение:

1. Если лицо распознано — пароль не запрашивается.
2. Если лицо не распознано, камера занята или истёк таймаут — появляется обычный запрос пароля.
3. После неверного пароля доступ не предоставляется.

Если что-то пошло не так, в открытой root-сессии восстановите конфигурацию:

```bash
cp -a /root/sudo.pam.backup /etc/pam.d/sudo

```

Не изменяйте `/etc/pam.d/system-auth` без отдельной резервной root-сессии. Для первого теста лучше использовать `sudo`, а не вход в систему через display manager.

Для точечного теста PAM можно использовать `pamtester`, но запускать его нужно из уже открытой root-сессии, так как шаблоны доступны только root:

```bash
sudo pacman -S pamtester
pamtester sudo USERNAME authenticate

```

## Качество кадра и антиспуфинг

Перед распознаванием модуль проверяет:

* ровно одно лицо в кадре;
* минимальный и максимальный размер лица;
* среднюю яркость и контраст;
* резкость по дисперсии лапласиана (отсечение motion blur);
* наклон головы по глазам (roll не более 20 градусов);
* уверенность детектора.

Это базовая проверка качества, а не полноценный anti-spoofing. Обычная RGB-камера уязвима к фото, экрану ноутбука и видеозаписи. IR-камера с подсветкой значительно усложняет такие атаки, но конкретный результат зависит от оборудования. Не используйте RGB-режим как единственный фактор доступа к критическим системам.

## Безопасность

* Шаблоны хранятся только в `/var/lib/pam-faceid` с владельцем `root:root` и режимом `0600`.
* Каталог шаблонов должен иметь права `0700`; модуль отказывается работать с каталогом или файлом-симлинком.
* Файлы открываются через `openat` + `O_NOFOLLOW`, проверяются `fstat`, тип, владелец, права и CRC32.
* Запись выполняется атомарно через временный файл, `fsync` и `renameat`.
* Камера освобождается на всех путях завершения.
* В syslog/journald не записываются embedding-векторы и другие биометрические данные.
* Embedding не является самим изображением, но остаётся биометрическим идентификатором. Удаляйте шаблон командой `faceid-ctl remove`, если он больше не нужен.

## Диагностика

Логи PAM:

```bash
journalctl -b | grep pam_faceid

```

Проверка камер:

```bash
ls -l /dev/video*
v4l2-ctl --list-devices

```

Типичные причины неудачи:

* модели не загружены -> запустите `download-models.sh`;
* камера занята другим приложением -> закройте его;
* лицо слишком маленькое или размытое -> подойдите ближе и стабилизируйте камеру;
* несколько лиц в кадре -> оставьте одно;
* слишком тёмное или пересвеченное изображение;
* IR-камера выдаёт неожиданный формат -> попробуйте `device=rgb` или явный `/dev/videoX`;
* score немного ниже порога -> повторите регистрацию при лучшем освещении или измените `threshold` после тестов.

## Лицензия

Код проекта распространяется по лицензии MIT. Модели YuNet и SFace имеют собственные лицензии из OpenCV Zoo.