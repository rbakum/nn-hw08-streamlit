import io
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from model import CLASSES, IMG_SIZE, MODEL_NAME, load_model, predict

MAX_FILE_MB = 10          # більші файли не приймаємо
MIN_SIDE_PX = 32          # менші картинки модель не розгледить
MAX_PIXELS = 50_000_000   # більше 50 Мп — підозріло («zip-бомба» з пікселів), не відкриваємо
EXAMPLES_DIR = Path(__file__).parent / "examples"
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

st.set_page_config(page_title="Хто це з «Історії іграшок»?", page_icon="🤠", layout="centered")


@st.cache_resource  # модель вантажиться один раз на весь сервер
def get_model():
    return load_model()


def open_image(name: str, data: bytes) -> tuple[Image.Image | None, str | None]:
    """Відкриває файл як картинку. Повертає (картинка, None) або (None, текст помилки)."""
    if len(data) == 0:
        return None, f"«{name}» — порожній файл."
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return None, f"«{name}» важить {len(data) / 1024 / 1024:.1f} МБ, а можна до {MAX_FILE_MB} МБ."
    try:
        image = Image.open(io.BytesIO(data))
        image.verify()                       # перевіряє, що файл не битий
        image = Image.open(io.BytesIO(data))  # після verify() картинку треба відкрити заново
        if image.width * image.height > MAX_PIXELS:
            return None, f"«{name}» має завелику роздільність ({image.width}×{image.height}), такий файл не обробляю."
        image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return None, f"«{name}» має завелику роздільність, такий файл не обробляю."
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None, f"«{name}» — це не картинка або файл пошкоджений. Підійдуть JPG, PNG, WEBP, BMP чи GIF."
    if min(image.size) < MIN_SIDE_PX:
        return None, f"«{name}» замала ({image.width}×{image.height} px), треба хоча б {MIN_SIDE_PX}×{MIN_SIDE_PX}."
    return image, None


def show_result(name: str, image: Image.Image, top_k: int, threshold: float, show_crop: bool):
    with st.spinner("Розпізнаю..."):
        results, crop = predict(get_model(), image)
    best = results[0]

    st.divider()
    col_img, col_res = st.columns([1, 1.6])
    with col_img:
        st.image(image, caption=name, width=190)
        if show_crop:
            st.image(crop, caption=f"Що бачить модель ({IMG_SIZE[0]}×{IMG_SIZE[1]})", width=120)
    with col_res:
        if best["prob"] >= threshold:
            st.success(f"### {best['emoji']} {best['uk']}\nУпевненість **{best['prob']:.1%}** — {best['about']}.")
        else:
            st.warning(
                f"**Модель не впевнена** (найбільше {best['prob']:.1%} за «{best['uk']}», "
                f"а поріг {threshold:.0%}). Можливо, на картинці немає жодного з п'яти героїв."
            )
        st.caption(f"Топ-{top_k} варіантів:")
        for r in results[:top_k]:
            st.progress(r["prob"], text=f"{r['emoji']} {r['uk']} — {r['prob']:.1%}")

    st.session_state.history.append(
        {"Файл": name, "Відповідь": f"{best['emoji']} {best['uk']}" if best["prob"] >= threshold else "❓ не впевнена",
         "Упевненість": f"{best['prob']:.1%}"}
    )


if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Бічна панель: модель і налаштування ----------
with st.sidebar:
    st.header("⚙️ Налаштування")
    top_k = st.slider("Скільки варіантів показати (top-k)", 1, len(CLASSES), 3)
    threshold = st.slider("Поріг упевненості", 0.0, 1.0, 0.60, 0.05,
                          help="Якщо найкращий варіант нижче порогу, додаток скаже, що модель не впевнена.")
    show_crop = st.checkbox("Показувати, що бачить модель", value=False,
                            help="Модель бачить квадрат 160×160, вирізаний з центру картинки.")
    st.divider()
    st.subheader("🧠 Модель")
    st.markdown(
        f"**{MODEL_NAME}**\n\n"
        "Основа — EfficientNetV2-B0 з ImageNet, донавчена на власному наборі з ~460 картинок "
        "(ДЗ №4). Точність на тестовому наборі — **94.8 %**."
    )
    st.markdown("**Класи:**\n" + "\n".join(f"- {c['emoji']} {c['uk']} — {c['about']}" for c in CLASSES))

# ---------- Основна частина ----------
st.title("🤠 Хто це з «Історії іграшок»?")
st.write(
    "Завантажте фото чи кадр з одним із героїв — **Вуді, Базз Лайтер, Джессі, Рекс або Гем** — "
    "і модель скаже, хто це."
)
st.caption(f"Модель: {MODEL_NAME}")

with st.spinner("Завантажую модель..."):
    get_model()

tab_upload, tab_examples = st.tabs(["📤 Свої картинки", "🖼️ Приклади"])

with tab_upload:
    files = st.file_uploader(
        "Перетягніть сюди одну чи кілька картинок (JPG, PNG, WEBP, BMP, GIF, до 10 МБ)",
        accept_multiple_files=True,
    )
    if files and st.button("Розпізнати", type="primary"):
        for f in files:
            image, error = open_image(f.name, f.getvalue())
            if error:
                st.error("⚠️ " + error)
            else:
                show_result(f.name, image, top_k, threshold, show_crop)

with tab_examples:
    examples = sorted(EXAMPLES_DIR.glob("*.jpg"))
    if not examples:
        st.info("Прикладів немає.")
    else:
        st.write("Фото з Діснейлендів, яких модель під час навчання не бачила.")
        cols = st.columns(len(examples))
        for col, path in zip(cols, examples):
            col.image(str(path), caption=path.name, width=130)
        choice = st.selectbox("Оберіть приклад", [p.name for p in examples])
        if st.button("Розпізнати приклад", type="primary"):
            path = EXAMPLES_DIR / choice
            image, error = open_image(path.name, path.read_bytes())
            if error:
                st.error("⚠️ " + error)
            else:
                show_result(path.name, image, top_k, threshold, show_crop)

if st.session_state.history:
    st.divider()
    with st.expander(f"🕘 Історія прогнозів ({len(st.session_state.history)})"):
        st.dataframe(st.session_state.history[::-1], width="stretch", hide_index=True)
        if st.button("Очистити історію"):
            st.session_state.history = []
            st.rerun()
