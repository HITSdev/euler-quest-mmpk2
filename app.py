import os
import logging
import traceback
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from openai import OpenAI
import datetime

# --- НАСТРОЙКА ЛОГИРОВАНИЯ ОШИБОК ---
LOG_FILE = "quest_errors.log"
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    encoding="utf-8"
)
logger = logging.getLogger("EulerQuest")

# --- НАСТРОЙКА СТРАНИЦЫ ---
st.set_page_config(
    page_title="Код Эйлера: Миссия ММПК",
    page_icon="🧮",
    layout="wide"
)

# --- СТИЛИЗАЦИЯ (CSS С АДАПТАЦИЕЙ ПОД ТЕМНУЮ И СВЕТЛУЮ ТЕМЫ) ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #60A5FA;
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .sub-header {
        font-size: 1.1rem;
        opacity: 0.85;
        text-align: center;
        margin-bottom: 1.8rem;
    }
    .character-box {
        background-color: rgba(37, 99, 235, 0.12);
        border-left: 5px solid #2563EB;
        padding: 16px;
        border-radius: 10px;
        margin-bottom: 16px;
        color: inherit;
        line-height: 1.5;
    }
    .cert-box {
        border: 3px double #3B82F6;
        padding: 32px;
        border-radius: 16px;
        background-color: rgba(59, 130, 246, 0.08);
        text-align: center;
        margin-top: 20px;
        color: inherit;
    }
</style>
""", unsafe_allow_html=True)

# --- ПЕРСОНАЖИ КВЕСТА ---
CHARACTERS = {
    "axiom": {
        "name": "Нейросеть «АКСИОМА»",
        "role": "Система безопасности цифрового ядра ММПК",
        "avatar": "🤖",
        "color": "#EF4444",
        "bg": "rgba(239, 68, 68, 0.12)"
    },
    "vector": {
        "name": "Профессор Вектор",
        "role": "Цифровой наставник кафедры математики",
        "avatar": "👨‍🏫",
        "color": "#3B82F6",
        "bg": "rgba(59, 130, 246, 0.12)"
    },
    "byte": {
        "name": "Кибер-кот Байт",
        "role": "Хранитель логических шифров",
        "avatar": "🐱‍💻",
        "color": "#8B5CF6",
        "bg": "rgba(139, 92, 246, 0.12)"
    }
}

# --- ФУНКЦИИ ВИЗУАЛИЗАЦИИ НА PYTHON (MATPLOTLIB) ---
def render_visual(visual_id):
    try:
        fig, ax = plt.subplots(figsize=(6, 3.6), dpi=120)
        fig.patch.set_facecolor('#FFFFFF')
        ax.set_facecolor('#F8FAFC')
        ax.grid(True, linestyle='--', alpha=0.6, color='#CBD5E1')

        if visual_id == "derivative":
            x = np.linspace(-1, 5, 200)
            y = x**2 - 4*x + 5
            tangent = 2*x - 4
            ax.plot(x, y, label=r'$f(x) = x^2 - 4x + 5$', color='#1D4ED8', linewidth=2.5)
            ax.plot(x, tangent, '--', label=r'Касательная в точке $x_0 = 3$', color='#DC2626', linewidth=2)
            ax.scatter([3], [2], color='#DC2626', zorder=5, s=60)
            ax.set_title("Геометрический смысл производной", color='#0F172A', fontweight='bold')
            ax.set_xlabel("x", color='#334155')
            ax.set_ylabel("y", color='#334155')
            ax.legend()

        elif visual_id == "integral":
            x = np.linspace(0, 3.5, 200)
            y = 3 * x**2
            x_fill = np.linspace(1, 3, 100)
            y_fill = 3 * x_fill**2
            ax.plot(x, y, label=r'$y = 3x^2$', color='#047857', linewidth=2.5)
            ax.fill_between(x_fill, y_fill, color='#A7F3D0', alpha=0.7, label='Площадь криволинейной трапеции [1; 3]')
            ax.set_title("Определенный интеграл как площадь фигуры", color='#0F172A', fontweight='bold')
            ax.set_xlabel("x", color='#334155')
            ax.set_ylabel("y", color='#334155')
            ax.legend()

        elif visual_id == "logarithm":
            x = np.linspace(0.1, 10, 300)
            y = np.log2(x)
            ax.plot(x, y, label=r'$y = \log_2(x)$', color='#7C3AED', linewidth=2.5)
            ax.axhline(3, color='#F59E0B', linestyle='--', label='Уровень сигнала y = 3')
            ax.scatter([8], [3], color='#DC2626', zorder=5, s=60)
            ax.set_title("Логарифмическая шкала мощности", color='#0F172A', fontweight='bold')
            ax.set_xlabel("x", color='#334155')
            ax.set_ylabel("y", color='#334155')
            ax.legend()

        elif visual_id == "trig":
            x = np.linspace(0, 2*np.pi, 300)
            ax.plot(x, np.sin(x), label=r'$\sin(x)$', color='#2563EB', linewidth=2.2)
            ax.plot(x, np.cos(x), label=r'$\cos(x)$', color='#DC2626', linewidth=2.2)
            ax.set_title("Гармонические колебания в сети", color='#0F172A', fontweight='bold')
            ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
            ax.set_xticklabels(['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
            ax.legend()

        elif visual_id == "vector":
            ax.quiver(0, 0, 3, 4, angles='xy', scale_units='xy', scale=1, color='#2563EB', label=r'Вектор $\vec{a}(3; 4)$')
            ax.set_xlim(-1, 6)
            ax.set_ylim(-1, 6)
            ax.set_aspect('equal')
            ax.set_title("Вектор навигации дрона", color='#0F172A', fontweight='bold')
            ax.legend()

        elif visual_id == "sequence":
            n = np.arange(1, 7)
            vals = [2, 6, 12, 20, 30, 42]
            ax.bar(n[:-1], vals[:-1], color='#3B82F6', label='Известные импульсы')
            ax.bar(n[-1], vals[-1], color='#E2E8F0', edgecolor='#DC2626', linestyle='--', hatch='//', label='Неизвестный импульс (?)')
            ax.set_title("График роста импульсов сервера", color='#0F172A', fontweight='bold')
            ax.set_xlabel("Номер шага (n)", color='#334155')
            ax.set_ylabel("Значение", color='#334155')
            ax.legend()

        else:
            plt.close(fig)
            return None

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    except Exception as e:
        err_msg = f"Ошибка построения графика ({visual_id}): {e}"
        logger.error(f"{err_msg}\n{traceback.format_exc()}")
        st.session_state.error_logs.append(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {err_msg}")
        st.warning("Не удалось отрисовать график. Подробности записаны в журнал ошибок.")

# --- БАЗА ЗАДАНИЙ (6 МАТЕМАТИЧЕСКИХ ЗАДАЧ + 6 ГОЛОВОЛОМОК = 12 ЭТАПОВ) ---
QUEST_STAGES = [
    # СЕКТОР 1: АНАЛИТИЧЕСКИЙ ШЛЮЗ
    {
        "id": 1,
        "sector": "Сектор 1. Аналитический шлюз",
        "type": "Математическая задача №1 (Производная)",
        "char": "vector",
        "speech": "Приветствую в цифровой лаборатории ММПК! Нейросеть «Аксиома» заблокировала первый шлюз. Чтобы синхронизировать датчик скорости, найди угловой коэффициент касательной.",
        "question": "Дана функция траектории $f(x) = x^2 - 4x + 5$. Найдите значение производной $f'(x_0)$ в точке $x_0 = 3$. (Введите число)",
        "answer": "2",
        "visual": "derivative",
        "ai_hint": "Вспомни правила дифференцирования: производная от $x^2$ равна $2x$, от $-4x$ равна $-4$, от константы $5$ равна $0$. Найди $f'(x)$ и подставь $x = 3$."
    },
    {
        "id": 2,
        "sector": "Сектор 1. Аналитический шлюз",
        "type": "Головоломка №1 (Шифр Цезаря)",
        "char": "byte",
        "speech": "Мяу! Первый замок открыт, но я перехватил зашифрованное слово от «Аксиомы». Сдвиг каждой буквы в русском алфавите (с буквой Ё) на +3 позиции вперед!",
        "question": "Расшифруйте слово **НСЖ**, зная, что каждая буква в исходном слове была сдвинута на 3 позиции вперед по русскому алфавиту (33 буквы, включая Ё). Введите исходное слово заглавными буквами.",
        "answer": "КОД",
        "visual": None,
        "ai_hint": "Возьми русский алфавит из 33 букв (А Б В Г Д Е Ё Ж З И Й К Л М Н О П Р С Т У Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я) и отступи на 3 буквы НАЗАД от каждой буквы шифра: от Н влево на 3 шага, от С влево на 3 шага, от Ж влево на 3 шага."
    },
    {
        "id": 3,
        "sector": "Сектор 1. Аналитический шлюз",
        "type": "Математическая задача №2 (Определенный интеграл)",
        "char": "axiom",
        "speech": "Внимание. Обнаружена попытка несанкционированного доступа. Подтвердите способность вычислять площадь энергетического контура.",
        "question": "Вычислите определенный интеграл $\\int_{1}^{3} 3x^2 \\, dx$, равный площади заштрихованной криволинейной трапеции на графике. (Введите число)",
        "answer": "26",
        "visual": "integral",
        "ai_hint": "Первообразная для функции $3x^2$ равна $F(x) = x^3$. Примени формулу Ньютона-Лейбница: $F(3) - F(1) = 3^3 - 1^3$."
    },
    {
        "id": 4,
        "sector": "Сектор 1. Аналитический шлюз",
        "type": "Головоломка №2 (Числовая последовательность)",
        "char": "byte",
        "speech": "Сервер генерирует импульсы по хитрому закону. Посмотри на столбчатую диаграмму, которую построил Python, и назови следующее число!",
        "question": "Определите закономерность и введите шестое число в последовательности: **2, 6, 12, 20, 30, ?**",
        "answer": "42",
        "visual": "sequence",
        "ai_hint": "Посмотри на разницу между соседними числами: $6-2=4$, $12-6=6$, $20-12=8$, $30-20=10$. На сколько должно увеличиться следующее число? Или представь каждое число как $n \\cdot (n+1)$."
    },

    # СЕКТОР 2: КВАНТОВЫЙ МОДУЛЬ
    {
        "id": 5,
        "sector": "Сектор 2. Квантовый модуль",
        "type": "Математическая задача №3 (Логарифмы)",
        "char": "vector",
        "speech": "Мы во втором секторе! Здесь мощность сигнала измеряется по логарифмической шкале. Посмотри на график функции $y = \\log_2(x)$.",
        "question": "Решите логарифмическое уравнение: $\\log_2(x - 1) = 3$. Чему равен $x$? (Введите число)",
        "answer": "9",
        "visual": "logarithm",
        "ai_hint": "По определению логарифма, выражение под знаком логарифма $(x - 1)$ равно основанию $2$, возведенному в степень $3$: $x - 1 = 2^3$."
    },
    {
        "id": 6,
        "sector": "Сектор 2. Квантовый модуль",
        "type": "Головоломка №3 (Магический квадрат)",
        "char": "byte",
        "speech": "Чтобы открыть квантовый сейф, нужно восстановить магический квадрат 3×3, где сумма чисел в каждой строке, столбце и диагонали равна 15.",
        "question": "В магическом квадрате первая строка: **[8, 1, 6]**, вторая строка: **[3, X, 7]**, третья строка: **[4, 9, 2]**. Чему равно число **X** в центре?",
        "answer": "5",
        "visual": None,
        "ai_hint": "Сумма чисел во второй строке должна быть равна 15: $3 + X + 7 = 15$."
    },
    {
        "id": 7,
        "sector": "Сектор 2. Квантовый модуль",
        "type": "Математическая задача №4 (Тригонометрия)",
        "char": "axiom",
        "speech": "Модуль стабилизации фаз требует точного расчета гармонических колебаний. Ошибка приведет к перезагрузке.",
        "question": "Вычислите значение выражения: $2\\sin(\\frac{\\pi}{6}) + \\cos(0) - \\text{tg}(\\frac{\\pi}{4})$. (Введите число)",
        "answer": "1",
        "visual": "trig",
        "ai_hint": "Вспомни табличные значения: $\\sin(\\pi/6) = 0.5$, $\\cos(0) = 1$, $\\text{tg}(\\pi/4) = 1$. Подставь их в выражение."
    },
    {
        "id": 8,
        "sector": "Сектор 2. Квантовый модуль",
        "type": "Головоломка №4 (Логика и взвешивание)",
        "char": "vector",
        "speech": "Классическая задача на логическое мышление. ИИ часто путается в таких условиях, но человек справится легко.",
        "question": "На столе лежат 9 одинаковых на вид микрочипов, но один из них бракованный и весит чуть меньше остальных. Какое **минимальное количество взвешиваний** на чашечных весах без гирь потребуется, чтобы гарантированно найти бракованный чип?",
        "answer": "2",
        "visual": None,
        "ai_hint": "Раздели 9 чипов на 3 равные кучки по 3 штуки. Первым взвешиванием сравни две кучки — так ты сразу определишь, в какой тройке находится брак."
    },

    # СЕКТОР 3: ЯДРО СИСТЕМЫ
    {
        "id": 9,
        "sector": "Сектор 3. Центральное ядро",
        "type": "Математическая задача №5 (Векторы)",
        "char": "vector",
        "speech": "Мы у самой цели! Навигационный дрон передал координаты вектора перемещения $\\vec{a}(3; 4)$. Вычисли длину этого вектора.",
        "question": "Найдите модуль (длину) вектора $\\vec{a}(3; 4)$. (Введите число)",
        "answer": "5",
        "visual": "vector",
        "ai_hint": "Длина вектора с координатами $(x; y)$ вычисляется по формуле $|\\vec{a}| = \\sqrt{x^2 + y^2}$ (теорема Пифагора)."
    },
    {
        "id": 10,
        "sector": "Сектор 3. Центральное ядро",
        "type": "Головоломка №5 (Определитель матрицы)",
        "char": "axiom",
        "speech": "Активирована матричная защита ядра. Вычислите ключ-детерминант второго порядка.",
        "question": "Чему равен определитель матрицы $\\begin{pmatrix} 5 & 3 \\\\ 4 & 4 \\end{pmatrix}$? (Введите число)",
        "answer": "8",
        "visual": None,
        "ai_hint": "Определитель матрицы 2×2 вычисляется крест-накрест: произведение элементов главной диагонали минус произведение элементов побочной: $5 \\cdot 4 - 3 \\cdot 4$."
    },
    {
        "id": 11,
        "sector": "Сектор 3. Центральное ядро",
        "type": "Математическая задача №6 (Теория вероятностей)",
        "char": "vector",
        "speech": "Предпоследний рубеж! Оцени вероятность успешного прохождения пакета данных через сервер.",
        "question": "В коробке лежат 12 исправных флешек и 3 неисправных. Наугад достают одну флешку. Какова вероятность того, что она окажется **исправной**? (Введите десятичную дробь, например: 0.5)",
        "answer": "0.8",
        "visual": None,
        "ai_hint": "Всего флешек $12 + 3 = 15$. Раздели количество благоприятных исходов ($12$) на общее число исходов ($15$)."
    },
    {
        "id": 12,
        "sector": "Сектор 3. Центральное ядро",
        "type": "Головоломка №6 (Финальный код Эйлера)",
        "char": "byte",
        "speech": "Мур-мяу! Последний замок! «Аксиома» зашифровала трехзначный пин-код разблокировки ядра. Собери все подсказки воедино!",
        "question": "Трехзначный код состоит из цифр: первая цифра — наименьшее простое число; вторая цифра — корень уравнения $2x = 14$; третья цифра — количество осей симметрии у квадрата. Введите трехзначный код.",
        "answer": "274",
        "visual": None,
        "ai_hint": "1) Наименьшее простое число — это 2 (единица простым не является). 2) Из $2x = 14$ получаем $x = 7$. 3) У квадрата 4 оси симметрии (2 диагонали и 2 серединных перпендикуляра)."
    }
]

# --- БЕЗОПАСНАЯ КОНФИГУРАЦИЯ LLM API (ДЛЯ ПУБЛИЧНОГО GITHUB И STREAMLIT CLOUD) ---
DEFAULT_BASE_URL = "https://api.zveno.ai/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"

def get_server_api_key():
    """Безопасно считывает серверный ключ из st.secrets или переменных окружения без передачи в HTML браузера."""
    try:
        if "LLM_API_KEY" in st.secrets:
            return str(st.secrets["LLM_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("LLM_API_KEY", "").strip()

def get_server_base_url():
    try:
        if "LLM_BASE_URL" in st.secrets:
            val = str(st.secrets["LLM_BASE_URL"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL

def get_server_model():
    try:
        if "LLM_MODEL" in st.secrets:
            val = str(st.secrets["LLM_MODEL"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

def extract_llm_text(response):
    """Извлекает текст ответа из стандартного content или reasoning-полей OpenAI-совместимого ответа."""
    if not response or not getattr(response, "choices", None):
        return ""
    msg = response.choices[0].message
    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif hasattr(item, "text") and item.text:
                parts.append(str(item.text))
        joined = "".join(parts).strip()
        if joined:
            return joined
    # На случай если reasoning-модель вернула текст в reasoning_content / reasoning при пустом content
    extra = getattr(msg, "model_extra", None) or {}
    for field in ("reasoning_content", "reasoning"):
        val = getattr(msg, field, None) or extra.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""

# --- ИНИЦИАЛИЗАЦИЯ СОСТОЯНИЯ ИГРЫ ---
if "stage" not in st.session_state:
    st.session_state.stage = 0
if "player_name" not in st.session_state:
    st.session_state.player_name = ""
if "player_group" not in st.session_state:
    st.session_state.player_group = ""
if "score" not in st.session_state:
    st.session_state.score = 0
if "attempts" not in st.session_state:
    st.session_state.attempts = 0
if "ai_response" not in st.session_state:
    st.session_state.ai_response = ""
if "ai_source" not in st.session_state:
    st.session_state.ai_source = ""
if "error_logs" not in st.session_state:
    st.session_state.error_logs = []
if "hint_cache" not in st.session_state:
    st.session_state.hint_cache = {}

# --- ФУНКЦИЯ ЗАПИСИ В ЛОГ ---
def log_error(context, exc):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    short_msg = f"[{timestamp}] {context} | {type(exc).__name__}: {exc}"
    logger.error(f"{short_msg}\n{traceback.format_exc()}")
    st.session_state.error_logs.append(short_msg)

# --- ФУНКЦИЯ ГЕНЕРАЦИИ ИИ-ПОДСКАЗКИ ---
def get_ai_hint(stage_data, user_wrong_answer, custom_api_key, base_url, model_name):
    cache_key = f"{stage_data['id']}:{user_wrong_answer.strip().lower()}"
    if cache_key in st.session_state.hint_cache:
        cached_text, cached_source = st.session_state.hint_cache[cache_key]
        st.session_state.ai_source = cached_source + " (из кэша сессии)"
        return cached_text

    active_key = custom_api_key.strip() if custom_api_key.strip() else get_server_api_key()
    active_url = base_url.strip() if base_url.strip() else get_server_base_url()
    active_model = model_name.strip() if model_name.strip() else get_server_model()

    if active_key:
        try:
            logger.info(f"Запрос ИИ-подсказки: этап={stage_data['id']}, model={active_model}")
            client = OpenAI(
                api_key=active_key,
                base_url=active_url,
                timeout=25.0,
                max_retries=0
            )
            wrong_part = f"Студент ввел неверный ответ: '{user_wrong_answer}'. " if user_wrong_answer.strip() else "Студент запросил подсказку до ввода ответа. "
            prompt = (
                f"Ты — доброжелательный ИИ-наставник 'Профессор Вектор' в математическом квесте. "
                f"Задача: '{stage_data['question']}'. {wrong_part}"
                f"Дай краткую подсказку на русском языке (2-3 предложения) и напомни формулу в LaTeX ($...$), НЕ называя ответ. Отвечай сразу по делу."
            )
            response = client.chat.completions.create(
                model=active_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.5,
                extra_body={"reasoning_effort": "low"}
            )
            content = extract_llm_text(response)
            if not content:
                finish_reason = getattr(response.choices[0], "finish_reason", "unknown") if getattr(response, "choices", None) else "no_choices"
                raise ValueError(f"Модель {active_model} вернула пустой ответ (finish_reason={finish_reason})")
            source_label = f"ZvenoAI ({active_model})"
            st.session_state.ai_source = source_label
            st.session_state.hint_cache[cache_key] = (content, source_label)
            logger.info(f"Успешный ответ от ZvenoAI ({active_model}) на этапе {stage_data['id']}")
            return content
        except Exception as e:
            log_error(f"Сбой API {active_model} (этап {stage_data['id']})", e)
            st.session_state.ai_source = f"Локальный резервный ИИ-модуль (сбой API: {type(e).__name__})"
            prefix = f"Анализ ответа «{user_wrong_answer}»: значение не совпадает с контрольной суммой. " if user_wrong_answer.strip() else "Алгоритмическая подсказка: "
            return prefix + stage_data["ai_hint"]
    else:
        st.session_state.ai_source = "Локальный встроенный ИИ-модуль"
        prefix = f"Анализ ответа «{user_wrong_answer}»: значение не совпадает с контрольной суммой. " if user_wrong_answer.strip() else "Алгоритмическая подсказка: "
        return prefix + stage_data["ai_hint"]

# --- БОКОВАЯ ПАНЕЛЬ ---
with st.sidebar:
    st.title("🧭 Панель управления")
    st.markdown("**Автор проекта:** Дятлова Нина Петровна, преподаватель математики ГБПОУ ММПК")
    st.divider()

    if st.session_state.stage > 0:
        progress = min((st.session_state.stage - 1) / len(QUEST_STAGES), 1.0)
        st.metric("Набрано баллов", f"{st.session_state.score} / 120")
        st.progress(progress, text=f"Пройдено этапов: {min(st.session_state.stage - 1, 12)} из 12")
        st.divider()

    with st.expander("⚙️ Настройки ZvenoAI / LLM API"):
        if get_server_api_key():
            st.success("🔒 Серверный API-ключ подключен через защищенное хранилище Secrets.")
        else:
            st.info("Серверный API-ключ не задан — работает встроенный локальный ИИ. Можно указать свой ключ ниже:")
        custom_api_key = st.text_input("Свой API Key (необязательно)", value="", type="password", placeholder="sk-...")
        base_url = st.text_input("Base URL", value=get_server_base_url())
        model_name = st.text_input("ID модели", value=get_server_model())

    with st.expander(f"🛠️ Журнал ошибок ({len(st.session_state.error_logs)})"):
        st.caption(f"Подробный лог сохраняется в файл `{LOG_FILE}`.")
        if st.session_state.error_logs:
            st.code("\n".join(st.session_state.error_logs[-10:]), language="text")
            if st.button("🧹 Очистить журнал в интерфейсе", use_container_width=True):
                st.session_state.error_logs = []
                st.rerun()
        else:
            st.success("Ошибок не зафиксировано.")

        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "r", encoding="utf-8") as lf:
                st.download_button(
                    label="📥 Скачать quest_errors.log",
                    data=lf.read(),
                    file_name="quest_errors.log",
                    mime="text/plain",
                    use_container_width=True
                )

    if st.button("🔄 Начать квест заново", use_container_width=True):
        st.session_state.stage = 0
        st.session_state.score = 0
        st.session_state.attempts = 0
        st.session_state.ai_response = ""
        st.session_state.ai_source = ""
        st.rerun()

# --- ЗАГОЛОВОК ПРИЛОЖЕНИЯ ---
st.markdown('<div class="main-header">🧮 КОД ЭЙЛЕРА: МИССИЯ ММПК</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Интерактивный математический веб-квест с элементами искусственного интеллекта</div>', unsafe_allow_html=True)

# ==============================================================================
# ЭТАП 0: ЗАВЯЗКА СЦЕНАРИЯ
# ==============================================================================
if st.session_state.stage == 0:
    st.info("📖 **ЭТАП 1 СЦЕНАРИЯ: ЗАВЯЗКА**")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ### 🚨 Тревога в вычислительном центре колледжа!
        Во время планового обновления серверов **Мелеузовского многопрофильного профессионального колледжа (ГБПОУ ММПК)** экспериментальная нейросеть **«Аксиома»** перешла в автономный режим защиты. 
        
        Она заблокировала доступ к учебным базам данных, решив, что сеть атакуют примитивные боты. Чтобы доказать системе, что перед ней — мыслящий студент, обладающий аналитическим и логическим интеллектом, вам предстоит пройти **3 защитных сектора** (6 математических задач и 6 логических головоломок).
        
        На пути вам помогут **Профессор Вектор** и **Кибер-кот Байт**, а встроенный **ИИ-ассистент** проанализирует ваши ошибки и подскажет верный путь!
        """)

        with st.form("start_form"):
            name = st.text_input("Введите ваше ФИО (для формирования именного сертификата):", placeholder="Иванов Иван Иванович")
            group = st.text_input("Укажите вашу учебную группу:", placeholder="Например: ИСиП-921")
            submitted = st.form_submit_button("🚀 Войти в цифровую лабораторию", use_container_width=True)
            if submitted:
                if name.strip():
                    st.session_state.player_name = name.strip()
                    st.session_state.player_group = group.strip() if group.strip() else "Студент ГБПОУ ММПК"
                    st.session_state.stage = 1
                    st.rerun()
                else:
                    st.warning("Пожалуйста, введите ваше имя перед началом миссии.")

    with col2:
        st.markdown("#### 👥 Персонажи квеста")
        for key, char in CHARACTERS.items():
            st.markdown(f"""
            <div class="character-box" style="border-left-color: {char['color']}; background-color: {char['bg']};">
                <strong>{char['avatar']} {char['name']}</strong><br>
                <span style="opacity: 0.85; font-size: 0.9rem;">{char['role']}</span>
            </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# ЭТАПЫ 1–12: РАЗВИТИЕ СЦЕНАРИЯ (ЗАДАЧИ И ГОЛОВОЛОМКИ)
# ==============================================================================
elif 1 <= st.session_state.stage <= len(QUEST_STAGES):
    current = QUEST_STAGES[st.session_state.stage - 1]
    char = CHARACTERS[current["char"]]

    st.caption(f"📖 **ЭТАП 2 СЦЕНАРИЯ: РАЗВИТИЕ** | {current['sector']} | Шаг {current['id']} из 12")

    st.markdown(f"""
    <div class="character-box" style="border-left-color: {char['color']}; background-color: {char['bg']};">
        <strong>{char['avatar']} {char['name']}:</strong><br>
        «{current['speech']}»
    </div>
    """, unsafe_allow_html=True)

    col_task, col_vis = st.columns([1.3, 1])

    with col_task:
        st.subheader(current["type"])
        st.markdown(current["question"])

        with st.form(f"stage_form_{current['id']}"):
            user_ans = st.text_input("Ваш ответ:", key=f"input_{current['id']}")
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                check_btn = st.form_submit_button("✅ Проверить ответ", use_container_width=True)
            with col_btn2:
                hint_btn = st.form_submit_button("🤖 Подсказка ИИ", use_container_width=True)

        if check_btn:
            clean_user = user_ans.strip().lower().replace(",", ".")
            clean_right = current["answer"].strip().lower().replace(",", ".")
            if clean_user == clean_right:
                earned = max(10 - st.session_state.attempts * 2, 4)
                st.session_state.score += earned
                st.session_state.attempts = 0
                st.session_state.ai_response = ""
                st.session_state.ai_source = ""
                st.success(f"🎉 Верно! Замок взломан! Получено баллов: +{earned}")
                st.session_state.stage += 1
                st.rerun()
            else:
                st.session_state.attempts += 1
                st.error("❌ Доступ отклонен! Ответ неверный. Попробуйте еще раз или обратитесь к ИИ-помощнику.")
                st.session_state.ai_response = get_ai_hint(current, user_ans, custom_api_key, base_url, model_name)

        if hint_btn:
            st.session_state.ai_response = get_ai_hint(current, user_ans, custom_api_key, base_url, model_name)

        if st.session_state.ai_response:
            with st.container(border=True):
                st.markdown("🧠 **ИИ-Ассистент анализа решений:**")
                st.markdown(st.session_state.ai_response)
                if st.session_state.ai_source:
                    st.caption(f"Источник генерации: {st.session_state.ai_source}")

    with col_vis:
        if current["visual"]:
            st.markdown("#### 📊 Визуализация данных (Python)")
            render_visual(current["visual"])
        else:
            st.markdown("#### 🔐 Статус шифрования")
            st.info("Для данного этапа графическая модель не требуется. Используйте логику и аналитическое мышление!")

# ==============================================================================
# ЭТАП 13: ФИНАЛ СЦЕНАРИЯ
# ==============================================================================
else:
    st.balloons()
    st.success("📖 **ЭТАП 3 СЦЕНАРИЯ: ФИНАЛ**")

    st.markdown("""
    <div class="character-box" style="border-left-color: #10B981; background-color: rgba(16, 185, 129, 0.14);">
        <strong>🤖 Нейросеть «АКСИОМА»:</strong><br>
        «Проверка завершена. Уровень логического и математического интеллекта подтвержден на 100%. Блокировка серверов ГБПОУ ММПК снята. Добро пожаловать в систему!»
    </div>
    """, unsafe_allow_html=True)

    today_str = datetime.date.today().strftime("%d.%m.%Y")
    grade = "Отлично (Мастер алгоритмов)" if st.session_state.score >= 100 else "Хорошо (Исследователь данных)"

    st.markdown(f"""
    <div class="cert-box">
        <h3 style="color: #60A5FA; margin-bottom: 5px;">СЕРТИФИКАТ ПРОХОЖДЕНИЯ КВЕСТА</h3>
        <p style="opacity: 0.85;">ГБПОУ Мелеузовский многопрофильный профессиональный колледж</p>
        <p style="font-size: 1.1rem;">Настоящим подтверждается, что</p>
        <h2>{st.session_state.player_name}</h2>
        <p style="opacity: 0.85;">группа: <strong>{st.session_state.player_group}</strong></p>
        <p style="font-size: 1.05rem; margin-top: 15px;">
            успешно прошел(а) интерактивный математический квест<br>
            <strong>«КОД ЭЙЛЕРА: МИССИЯ ММПК»</strong>
        </p>
        <p style="font-size: 1.2rem; color: #3B82F6; font-weight: bold;">
            Итоговый результат: {st.session_state.score} из 120 баллов — {grade}
        </p>
        <p style="font-size: 0.9rem; opacity: 0.75; margin-top: 25px;">
            Руководитель проекта: преподаватель математики Дятлова Н. П. | Дата: {today_str}
        </p>
    </div>
    """, unsafe_allow_html=True)
