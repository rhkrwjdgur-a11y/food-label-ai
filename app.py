import streamlit as st
from google import genai
from google.genai import types
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import tempfile
import asyncio
import base64
import socket
import shutil
import requests
import time
import json
import math
import os
import io
import wave
import re
import datetime
import pandas as pd
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont, ImageOps
from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE_TYPE

# 선택적 라이브러리 안전 로드 (PyMuPDF, edge-tts, openpyxl)
try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    try:
        import pymupdf as fitz
        PYMUPDF_AVAILABLE = True
    except ImportError:
        PYMUPDF_AVAILABLE = False

try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False

try:
    import openpyxl
    from openpyxl.styles import (
        Font as XlFont,
        PatternFill as XlPatternFill,
        Alignment as XlAlignment,
        Border as XlBorder,
        Side as XlSide
    )
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

# ==========================================
# [1] UI 레이아웃 및 네트워크 방어 설정 (최상단 필수)
# ==========================================
st.set_page_config(page_title="연세유업 AI 위생·HACCP 교육 스튜디오", layout="wide")
socket.setdefaulttimeout(600)

# 고정 AI 모델 상수 (유료 Gemini Developer API 직결)
PLANNING_MODEL = "gemini-3.8-flash"
VISUAL_OMNI_MODEL = "gemini-3.1-flash-image"
MANDATORY_OPENING_LINE = "안녕하십니까, 식품안전팀 곽정혁입니다."

# ==========================================
# [2] 보안 접속 설정 (비밀번호: 2082)
# ==========================================
def check_password():
    def password_entered():
        if st.session_state["password"] == "2082":
            st.session_state["password_correct"] = True
            del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False
    if "password_correct" not in st.session_state:
        st.text_input("시스템 접속 비밀번호 입력", type="password", on_change=password_entered, key="password")
        return False
    elif not st.session_state["password_correct"]:
        st.text_input("비밀번호 오류. 다시 입력하세요.", type="password", on_change=password_entered, key="password")
        return False
    else:
        return True

# ==========================================
# [3] API 키 로드 (유료 Gemini Developer API 직결)
# ==========================================
GEMINI_API_KEY = (
    st.secrets.get("GEMINI_API_KEY")
    or st.secrets.get("GOOGLE_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
    or os.environ.get("GOOGLE_API_KEY")
    or ""
).strip().strip('"').strip("'")

DEFAULT_OPENAI_KEY = (
    st.secrets.get("OPENAI_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""
).strip().strip('"').strip("'")

def get_genai_client(api_key):
    if not api_key:
        return None
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta")
    )

def get_ffmpeg_binary():
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError(f"ffmpeg 실행 파일을 찾을 수 없습니다: {e}")

# ==========================================
# [4] 커스텀 CSS
# ==========================================
custom_theme_css = """
<style>
@media screen {
    html, body, [class*="css"] {
        color: #1e293b !important;
        font-family: '연세본문체', 'YonseiBody', '맑은 고딕', 'Malgun Gothic', -apple-system, sans-serif !important;
    }
    h1, h2, h3, h4 {
        font-family: '연세제목체', 'YonseiTitle', '맑은 고딕', 'Malgun Gothic', sans-serif !important;
    }
    [data-testid="stSidebar"] {
        background-color: #f8fafc !important;
        border-right: 1px solid #e2e8f0 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        border-bottom: 2px solid #e2e8f0 !important;
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: none !important;
        border-bottom: 3px solid transparent !important;
        border-radius: 0 !important;
        padding: 12px 16px !important;
        color: #64748b !important;
        font-weight: 600 !important;
    }
    .stTabs [aria-selected="true"] {
        border-bottom: 3px solid #0f172a !important;
        color: #0f172a !important;
        background-color: transparent !important;
    }
    .stButton>button {
        background-color: #0f172a !important;
        color: white !important;
        font-size: 15px !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 12px 24px !important;
        transition: all 0.2s ease-in-out;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    }
    .stButton>button:hover {
        background-color: #334155 !important;
        transform: translateY(-1px);
    }
    .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stFileUploader {
        border: 2px solid #cbd5e1 !important;
        border-radius: 6px !important;
        background-color: #ffffff !important;
    }
    hr {
        border-top: 2px solid #cbd5e1 !important;
        margin: 1.5em 0 !important;
    }
}
</style>
"""

# ==========================================
# [5] 깃허브 font/ 폴더 스캔 · 받침 잘림 방지 · 슬라이드 단위 통일형 Auto-Fit 엔진
# ==========================================
FONT_SEARCH_DIRS = ["font", "fonts", "폰트", "."]

FONT_SEARCH_MAP = {
    "연세제목체": {
        "exact_names": [
            "연세제목체.ttf", "연세제목체B.ttf", "연세제목체OTF.otf", "연세제목체.otf",
            "YonseiTitle.ttf", "YonseiTitleB.ttf", "YonseiTitle.otf"
        ],
        "keywords": ["연세제목", "yonseititle", "연세_제목", "yonsei_title"]
    },
    "연세본문체": {
        "exact_names": [
            "연세본문체.ttf", "연세본문체B.ttf", "연세본문체OTF.otf", "연세본문체.otf",
            "YonseiBody.ttf", "YonseiBodyB.ttf", "YonseiBody.otf"
        ],
        "keywords": ["연세본문", "yonseibody", "연세_본문", "yonsei_body"]
    },
    "맑은고딕": {
        "exact_names": [
            "malgunbd.ttf", "malgun.ttf", "맑은고딕.ttf", "맑은 고딕.ttf", "MalgunGothic.ttf"
        ],
        "keywords": ["malgun", "맑은고딕", "맑은 고딕"]
    }
}

def find_font_file(font_choice, is_bold=False, custom_font_paths=None):
    if custom_font_paths and custom_font_paths.get(font_choice):
        cp = custom_font_paths[font_choice]
        if os.path.exists(cp):
            return cp

    info = FONT_SEARCH_MAP.get(font_choice, FONT_SEARCH_MAP["맑은고딕"])

    if font_choice == "맑은고딕":
        target_files = ["malgunbd.ttf", "MalgunGothicBold.ttf"] if is_bold else ["malgun.ttf", "맑은고딕.ttf", "MalgunGothic.ttf"]
        for d in FONT_SEARCH_DIRS:
            for tf in target_files:
                cand = os.path.join(d, tf) if d != "." else tf
                if os.path.exists(cand):
                    return cand

    for d in FONT_SEARCH_DIRS:
        for exact_name in info["exact_names"]:
            cand = os.path.join(d, exact_name) if d != "." else exact_name
            if os.path.exists(cand):
                return cand

    for d in FONT_SEARCH_DIRS:
        if os.path.exists(d) and os.path.isdir(d):
            try:
                files_in_dir = sorted(os.listdir(d))
            except Exception:
                continue
            matched_files = []
            for fname in files_in_dir:
                lower_f = fname.lower()
                if lower_f.endswith((".ttf", ".otf", ".ttc")):
                    if any(kw in lower_f for kw in info["keywords"]):
                        matched_files.append(os.path.join(d, fname) if d != "." else fname)
            if matched_files:
                if is_bold:
                    for mf in matched_files:
                        if any(b_kw in os.path.basename(mf).lower() for b_kw in ["bold", "b.", "_b", "굵"]):
                            return mf
                return matched_files[0]

    system_fallbacks = [
        "C:/Windows/Fonts/malgunbd.ttf" if is_bold else "C:/Windows/Fonts/malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf" if is_bold else "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if is_bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    ]
    for fb in system_fallbacks:
        if os.path.exists(fb):
            return fb
    return None

def load_pil_font(font_choice, size, is_bold=False, custom_font_paths=None):
    font_path = find_font_file(font_choice, is_bold=is_bold, custom_font_paths=custom_font_paths)
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            pass
    for emergency_fb in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "C:/Windows/Fonts/malgun.ttf"]:
        if os.path.exists(emergency_fb):
            try:
                return ImageFont.truetype(emergency_fb, size)
            except Exception:
                pass
    return ImageFont.load_default()

def wrap_text_by_pixel(text, font, max_width, draw):
    if not text:
        return []
    cleaned_text = (
        str(text)
        .replace("•", "-")
        .replace("▸", "-")
        .replace("▪", "-")
        .replace("☑", "[V]")
        .replace("□", "[ ]")
    )
    lines = []
    for paragraph in cleaned_text.split('\n'):
        paragraph = paragraph.strip()
        if not paragraph:
            lines.append("")
            continue
        words = paragraph.split(' ')
        current_line = ""
        for word in words:
            test_line = f"{current_line} {word}".strip() if current_line else word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            if (bbox[2] - bbox[0]) <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = ""
                for ch in word:
                    test_ch = current_line + ch
                    bbox_c = draw.textbbox((0, 0), test_ch, font=font)
                    if (bbox_c[2] - bbox_c[0]) <= max_width:
                        current_line = test_ch
                    else:
                        if current_line:
                            lines.append(current_line)
                        current_line = ch
        if current_line:
            lines.append(current_line)
    return lines

def _measure_wrapped_block(lines, font, sz, line_spacing_ratio, draw):
    """한글 받침(ㅁ, ㅂ, ㅎ 등) 하단이 절대 잘리지 않도록 실제 바운딩 박스 높이에 안전 여백(+6px)을 더해 측정합니다."""
    if not lines:
        return 0, 0, []
    step_gap = max(4, int(round(sz * line_spacing_ratio)))
    empty_h = max(8, int(round(sz * 0.45)))
    line_metrics = []
    total_h = 0
    max_w = 0
    for idx, ln in enumerate(lines):
        if not ln:
            lh = empty_h
            lw = 0
            bb = (0, 0, 0, 0)
        else:
            bb = draw.textbbox((0, 0), ln, font=font)
            lw = bb[2] - bb[0]
            glyph_h = bb[3] - bb[1]
            lh = max(int(round(sz * 1.18)), glyph_h + 6)
        max_w = max(max_w, lw)
        gap = step_gap if (idx < len(lines) - 1 and ln) else 0
        line_metrics.append((ln, lw, lh, gap, bb))
        total_h += lh + gap
    return max_w, total_h, line_metrics

def compute_best_font_size(
    draw,
    text,
    box_coords,
    font_choice,
    max_font_size,
    min_font_size=12,
    is_bold=False,
    custom_font_paths=None,
    line_spacing_ratio=0.34,
    max_lines=None
):
    """주어진 박스 안에 잘림 없이 들어가는 최적의 폰트 크기와 그때의 텍스트 블록 높이를 사전 계산합니다."""
    if text is None or not str(text).strip():
        return int(max_font_size), 0
    raw_str = str(text).strip()
    x1, y1, x2, y2 = box_coords
    avail_w = max(24, x2 - x1)
    avail_h = max(18, y2 - y1)

    for sz in range(int(max_font_size), int(min_font_size) - 1, -1):
        ratio = line_spacing_ratio if sz > min_font_size + 2 else max(0.18, line_spacing_ratio * 0.68)
        f_cand = load_pil_font(font_choice, sz, is_bold=is_bold, custom_font_paths=custom_font_paths)
        lines = wrap_text_by_pixel(raw_str, f_cand, avail_w, draw)
        non_empty_cnt = sum(1 for l in lines if l)
        if max_lines is not None and non_empty_cnt > max_lines:
            continue
        mw, th, _ = _measure_wrapped_block(lines, f_cand, sz, ratio, draw)
        if mw <= avail_w + 2 and th <= avail_h:
            return sz, th

    f_min = load_pil_font(font_choice, int(min_font_size), is_bold=is_bold, custom_font_paths=custom_font_paths)
    lines_min = wrap_text_by_pixel(raw_str, f_min, avail_w, draw)
    _, th_min, _ = _measure_wrapped_block(lines_min, f_min, int(min_font_size), 0.16, draw)
    return int(min_font_size), th_min

def unify_sibling_font_sizes(size_list, max_spread=3):
    """
    동일 슬라이드 내 형제 카드들의 폰트 크기를 통일합니다.
    - 카드 간 편차가 작으면 100% 동일한 글자 크기로 통일합니다.
    - 한 카드에만 유독 글이 매우 많은 경우에도 최대 편차를 3px 이내로 제한해 시각적 통일성을 유지합니다.
    """
    if not size_list:
        return []
    min_s = min(size_list)
    return [min(s, min_s + max_spread) if (max(size_list) - min_s > 6) else min_s for s in size_list]

def draw_autofit_textbox(
    draw,
    text,
    box_coords,
    font_choice,
    max_font_size,
    min_font_size=11,
    fill=(30, 41, 59),
    is_bold=False,
    custom_font_paths=None,
    align="left",
    valign="top",
    line_spacing_ratio=0.34,
    max_lines=None
):
    """
    주어진 사각형 영역(box_coords) 안에 모든 문장이 단 한 글자도 잘리지 않고 들어가도록
    폰트 크기와 줄 간격을 자동 조절(Auto-Fit)하며, 한글 상하 여백을 정밀 보정해 렌더링합니다.
    """
    if text is None:
        return box_coords[1]
    raw_str = str(text).strip()
    x1, y1, x2, y2 = box_coords
    if not raw_str:
        return y1

    avail_w = max(24, x2 - x1)
    avail_h = max(18, y2 - y1)

    chosen_font = None
    chosen_metrics = []
    chosen_total_h = 0

    for sz in range(int(max_font_size), int(min_font_size) - 1, -1):
        ratio = line_spacing_ratio if sz > min_font_size + 2 else max(0.18, line_spacing_ratio * 0.68)
        f_cand = load_pil_font(font_choice, sz, is_bold=is_bold, custom_font_paths=custom_font_paths)
        lines = wrap_text_by_pixel(raw_str, f_cand, avail_w, draw)
        if max_lines is not None and sum(1 for l in lines if l) > max_lines:
            continue
        mw, th, metrics = _measure_wrapped_block(lines, f_cand, sz, ratio, draw)
        if mw <= avail_w + 2 and th <= avail_h:
            chosen_font = f_cand
            chosen_metrics = metrics
            chosen_total_h = th
            break

    if chosen_font is None:
        for sz in range(int(min_font_size), 8, -1):
            f_cand = load_pil_font(font_choice, sz, is_bold=is_bold, custom_font_paths=custom_font_paths)
            lines = wrap_text_by_pixel(raw_str, f_cand, avail_w, draw)
            mw, th, metrics = _measure_wrapped_block(lines, f_cand, sz, 0.14, draw)
            chosen_font = f_cand
            chosen_metrics = metrics
            chosen_total_h = th
            if th <= avail_h:
                break

    if valign == "center":
        cur_y = y1 + max(0, (avail_h - chosen_total_h) // 2)
    elif valign == "bottom":
        cur_y = y1 + max(0, avail_h - chosen_total_h)
    else:
        cur_y = y1

    for ln, lw, lh, gap, bb in chosen_metrics:
        if ln:
            if align == "center":
                cur_x = x1 + max(0, (avail_w - lw) // 2)
            elif align == "right":
                cur_x = x1 + max(0, avail_w - lw)
            else:
                cur_x = x1
            glyph_h = bb[3] - bb[1]
            y_pad = max(1, (lh - glyph_h) // 2)
            draw.text((cur_x - bb[0], cur_y - bb[1] + y_pad), ln, font=chosen_font, fill=fill)
        cur_y += lh + gap

    return cur_y

# ==========================================
# [6] 문서·동영상 변환, 리더 사진 및 분기 HACCP 마스터 엑셀 엔진
# ==========================================
CCP_MASTER_COLUMNS = [
    "슬라이드_순서",
    "사용여부",
    "팀_품목명",
    "구분",
    "CCP 공정명",
    "위해요소",
    "한계기준",
    "모니터링 방법 및 주기",
    "한계기준 이탈 시 개선조치",
    "슬라이드 하단 주석"
]

def get_default_ccp_master_df():
    """연세유업 아산공장 9개 팀·품목(총 15개 CCP) 기본 마스터 데이터프레임을 반환합니다."""
    rows = [
        {
            "슬라이드_순서": 1,
            "사용여부": "Y",
            "팀_품목명": "낙농관리팀(원유)",
            "구분": "CCP-1B",
            "CCP 공정명": "원유 저장",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": "원유 저장온도\n0℃~7℃",
            "모니터링 방법 및 주기": "작업 시작부터 종료까지\n2시간 간격",
            "한계기준 이탈 시 개선조치": (
                "① 수유작업자는 모니터링 온도가 한계기준을 이탈할 경우 해당 저유조의 원유 샘플을 채취하여 표준온도계로 온도를 재측정한다.\n"
                "② 재측정 온도가 한계기준을 이탈할 경우 냉각수 라인 밸브 및 DRAIN 밸브의 작동상태를 확인하며 냉각수 온도를 측정(기준: 6℃ 이하)하여 부적합 시 공무환경부문 유틸리티팀에 즉시 연락하여 조치한다.\n"
                "③ 재측정 온도가 한계기준을 이탈하지 않을 경우 자동온도센서의 작동 상태 및 이상 유무 확인을 위해 공무환경부문 담당자에게 즉시 연락하여 조치한다.\n"
                "④ 해당 저유조에서 보관중인 원유는 알코올, 산도, pH, 관능검사를 실시하여 폐기유무를 결정한다. 부적합 시 폐기처리하고 적합 판정(법적기준: 10℃ 이하) 시 선출고/살균하여 사용한다.\n"
                "⑤ 기록내용과 한계기준 이탈 여부는 일별로 낙농관리팀장이 확인한다.\n"
                "⑥ 한계기준을 벗어났을 때 개선조치 사항은 낙농관리팀장이 확인하고 원인을 분석하여 재발 방지토록 조치한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 2,
            "사용여부": "Y",
            "팀_품목명": "유제품가공팀(우유)",
            "구분": "CCP-1B",
            "CCP 공정명": "살균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": "내수: 130~135℃에서 2초 이상\n/\n수출: 127~130℃에서 15초 이상",
            "모니터링 방법 및 주기": "시작 시 1회\n이후 1회/1시간\n(1시간 미만일 경우 시작과 끝)",
            "한계기준 이탈 시 개선조치": (
                "① Flow diversion valve가 정상적으로 작동하고 바로 살균온도가 정상온도로 복귀하는 경우는 살균을 계속한다.\n"
                "② 살균온도가 정상온도로 복귀하지 못할 시에는 살균을 정지시키고 HWS-3007, 3135, 3570을 분해 정비하여 원인을 제거한 후 라인과 설비를 재 CIP하고 살균한다.\n"
                "③ 유량이 기준치(UHT: 20,000L/Hr, HTST/조제유: A호기 16,000L/Hr, C호기 11,000L/Hr)를 초과하였을 경우 재살균한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 2,
            "사용여부": "Y",
            "팀_품목명": "유제품가공팀(우유)",
            "구분": "CCP-2P",
            "CCP 공정명": "여과",
            "위해요소": "금속성 이물,\n유리 조각",
            "한계기준": "여과망 사이즈 / 파손 여부\n(카톤: 100mesh, 병: 120mesh)",
            "모니터링 방법 및 주기": "작업 전, 후\n육안 확인",
            "한계기준 이탈 시 개선조치": (
                "① 작업 개시 전 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 여과망 교체 후 작업 실시\n"
                "② 작업 종료 후 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 해당 생산분 전량 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 3,
            "사용여부": "Y",
            "팀_품목명": "유제품가공팀(유크림)",
            "구분": "CCP-1B",
            "CCP 공정명": "살균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": "온도: 92~100℃\n시간: 30초 이상",
            "모니터링 방법 및 주기": "시작 시 1회\n이후 1회/1시간\n(1시간 미만일 경우 시작과 끝)",
            "한계기준 이탈 시 개선조치": (
                "① Flow diversion valve가 정상적으로 작동하고 바로 살균온도가 정상온도로 복귀하는 경우는 살균을 계속한다.\n"
                "② 살균온도가 정상온도로 복귀하지 못할 시에는 살균을 정지시키고 HWS-3007, 3135, 3570을 분해 정비하여 원인을 제거한 후 라인과 설비를 재 CIP하고 살균한다.\n"
                "③ 유량이 기준치(500L/Hr)를 초과하였을 경우 재살균한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 3,
            "사용여부": "Y",
            "팀_품목명": "유제품가공팀(유크림)",
            "구분": "CCP-2P",
            "CCP 공정명": "여과",
            "위해요소": "금속성 이물,\n유리 조각",
            "한계기준": "여과망 사이즈 / 파손 여부\n(사이즈 80mesh)",
            "모니터링 방법 및 주기": "작업 전, 후\n육안 확인",
            "한계기준 이탈 시 개선조치": (
                "① 작업 개시 전 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 여과망 교체 후 작업 실시\n"
                "② 작업 종료 후 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 해당 생산분 전량 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 4,
            "사용여부": "Y",
            "팀_품목명": "유제품가공팀[발효유, 농후발효유]",
            "구분": "CCP-1B",
            "CCP 공정명": "배양액 살균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": "온도: 95~110℃\n시간: 4분 15초 이상",
            "모니터링 방법 및 주기": "시작 시 1회\n이후 1회/1시간\n(1시간 미만일 경우 시작과 끝)",
            "한계기준 이탈 시 개선조치": (
                "① Flow diversion valve가 정상적으로 작동하고 바로 살균온도가 정상온도로 복귀하는 경우는 살균을 계속한다.\n"
                "② 살균온도가 정상온도로 복귀하지 못할 시에는 살균을 정지시키고 P-4004, 2407을 분해 정비하여 원인을 제거한 후 라인과 설비를 재 CIP하고 살균한다.\n"
                "③ 유량이 기준치(7,000L/Hr)를 초과하였을 경우 재살균한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 4,
            "사용여부": "Y",
            "팀_품목명": "유제품가공팀[발효유, 농후발효유]",
            "구분": "CCP-2P",
            "CCP 공정명": "여과",
            "위해요소": "금속성 이물,\n유리 조각",
            "한계기준": "여과망 사이즈 / 파손 여부\n(병: 80mesh, 호상: 60mesh, 카톤: 50mesh)",
            "모니터링 방법 및 주기": "작업 전, 후\n육안 확인",
            "한계기준 이탈 시 개선조치": (
                "① 작업 개시 전 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 여과망 교체 후 작업 실시\n"
                "② 작업 종료 후 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 해당 생산분 전량 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 5,
            "사용여부": "Y",
            "팀_품목명": "병포장팀(발효유, 농후발효유)",
            "구분": "CCP-3P",
            "CCP 공정명": "금속검출기",
            "위해요소": "금속성 이물",
            "한계기준": "Fe: 1.5mm,\nSUS: 2.5mm\n이상 불검출",
            "모니터링 방법 및 주기": "작업 시작 전, 생산 종료 후 /\n2시간 간격",
            "한계기준 이탈 시 개선조치": (
                "1) 금속성 이물 검출의 경우\n"
                "① 담당자는 즉시 작업을 멈추고 병포장팀장과 품질안전센터장에게 보고한다.\n"
                "② 금속이 검출된 제품을 금속검출기에 재통과한다.\n"
                "③ 생산팀 및 품질담당자는 현물을 분석하여 발생된 금속이물을 확인한다.(금속이물 확인 불가 시 감도 이상으로 조치한다.)\n"
                "④ 금속이 검출된 제품은 폐기한다.\n"
                "2) 검출기 감도 이상 시\n"
                "① 담당자는 즉시 작업을 멈추고 병포장팀장에게 보고한다.\n"
                "② 담당자는 감도를 조정 후 정상적인 작동 시 재가동한다.\n"
                "③ 이전 모니터링 시점부터 검출시점까지 제품을 금속검출기에 재통과한다.\n"
                "3) 금속검출기 고장의 경우\n"
                "① 담당자는 즉시 작업을 멈추고 병포장팀장에게 보고한다.\n"
                "② 담당자는 즉시 고장을 수리하고, 즉각적인 수리가 불가능할 경우 공정품을 분리 보관한 후 수리가 끝나면 제품을 통과시켜 검사한다.\n"
                "③ 이전 모니터링 시점부터 고장시점까지 제품을 금속검출기에 재통과한다."
            ),
            "슬라이드 하단 주석": "CCP-3P 금속검출기는 떠먹는 발효유 포장기에 한함"
        },
        {
            "슬라이드_순서": 6,
            "사용여부": "Y",
            "팀_품목명": "상온제품가공1팀[두유, 음료, 환자용식품]",
            "구분": "CCP-1B",
            "CCP 공정명": "유액 살균·멸균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": (
                "주스, 음료(살균): 90~130℃에 30~37초간\n"
                "가공두유, 혼합음료, 환자용식품(멸균): 135~150℃에 30~45초간\n"
                "혼합음료, 환자용식품(직접식 멸균): 143~153℃에 3.6~4.4초간"
            ),
            "모니터링 방법 및 주기": "작업시작부터\n1시간 간격으로\n패널 모니터링",
            "한계기준 이탈 시 개선조치": (
                "① 90℃/135℃/143℃ 미만의 온도이면 자동화된 Program에 의해 생산이 중단되게 된다. 생산이 중단되면 CIP를 실시하고 장치 멸균 후 생산을 재개한다.\n"
                "② 90℃/135℃/143℃ 미만의 온도로 멸균된 제품이 포장되었으면 선별하여 폐기한다.\n"
                "③ 3.6초/30초 미만으로 살균된 유액이 있으면 폐기한다.\n"
                "④ 4.4초/37초/45초 초과하여 제품이 생산된 경우 중앙연구소장과 품질안전부문장 책임하에 관능검사 및 이화학검사를 실시하여 출고 여부를 결정한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 6,
            "사용여부": "Y",
            "팀_품목명": "상온제품가공1팀[두유, 음료, 환자용식품]",
            "구분": "CCP-2P",
            "CCP 공정명": "여과",
            "위해요소": "금속성 이물,\n유리 조각",
            "한계기준": "여과망 사이즈 / 파손 여부\n(사이즈 14)",
            "모니터링 방법 및 주기": "작업 전, 후\n육안 확인",
            "한계기준 이탈 시 개선조치": (
                "① 작업 개시 전 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 여과망 교체 후 작업 실시\n"
                "② 작업 종료 후 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 해당 생산분 전량 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 7,
            "사용여부": "Y",
            "팀_품목명": "상온제품가공1팀[우유류, 커피]",
            "구분": "CCP-1B",
            "CCP 공정명": "유액 멸균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": (
                "가공유(멸균): 135~150℃에 10~14초 / 30~37초간\n"
                "우유(멸균): 135~150℃에 10~14초간\n"
                "유당분해우유(멸균): 135~150℃에 3.6~4.4초간\n"
                "커피(멸균): 135~150℃에 10~14초간"
            ),
            "모니터링 방법 및 주기": "작업시작부터\n1시간 간격으로\n패널 모니터링",
            "한계기준 이탈 시 개선조치": (
                "① 135℃ 미만의 온도이면 자동화된 Program에 의해 생산이 중단되게 된다. 생산이 중단되면 CIP를 실시하고 장치 멸균 후 생산을 재개한다.\n"
                "② 135℃ 미만의 온도로 멸균된 제품이 포장되었으면 선별하여 폐기한다.\n"
                "③ 3.6초/10초/30초 미만으로 살균된 유액이 있으면 폐기한다.\n"
                "④ 4.4초/14초/37초 초과하여 제품이 생산된 경우 중앙연구소장과 품질안전부문장 책임하에 관능검사 및 이화학검사를 실시하여 출고 여부를 결정한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 7,
            "사용여부": "Y",
            "팀_품목명": "상온제품가공1팀[우유류, 커피]",
            "구분": "CCP-2P",
            "CCP 공정명": "여과",
            "위해요소": "금속성 이물,\n유리 조각",
            "한계기준": "여과망 사이즈 / 파손 여부\n(사이즈 14)",
            "모니터링 방법 및 주기": "작업 전, 후\n육안 확인",
            "한계기준 이탈 시 개선조치": (
                "① 작업 개시 전 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 여과망 교체 후 작업 실시\n"
                "② 작업 종료 후 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 해당 생산분 전량 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 8,
            "사용여부": "Y",
            "팀_품목명": "상온제품가공2팀[원액두유]",
            "구분": "CCP-1P",
            "CCP 공정명": "여과",
            "위해요소": "금속성 이물,\n유리 조각",
            "한계기준": "여과망 사이즈 / 파손 여부\n(사이즈 30 mesh)",
            "모니터링 방법 및 주기": "작업 전, 후\n육안 확인",
            "한계기준 이탈 시 개선조치": (
                "① 작업 개시 전 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 여과망 교체 후 작업 실시\n"
                "② 작업 종료 후 지정된 여과망의 사이즈가 아닐 경우 또는 파손되었을 경우 해당 생산분 전량 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 8,
            "사용여부": "Y",
            "팀_품목명": "상온제품가공2팀[원액두유]",
            "구분": "CCP-2B",
            "CCP 공정명": "두유액 살균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": "100℃~130℃\n3초 이상",
            "모니터링 방법 및 주기": "작업시작부터\n1시간 간격으로\n패널 모니터링",
            "한계기준 이탈 시 개선조치": (
                "① Flow diversion valve가 정상적으로 작동하고 바로 살균온도가 정상온도로 복귀하는 경우는 살균을 계속한다.\n"
                "② 살균온도가 정상온도로 복귀하지 못할 시에는 살균을 정지시키고 설비를 분해 정비하여 원인을 제거한 후 라인과 설비를 재 CIP하고 살균한다.\n"
                "③ 살균시간이 3초 미만(유량으로 4,500 L/Hr 이상)으로 살균된 유액이 있으면 폐기한다."
            ),
            "슬라이드 하단 주석": ""
        },
        {
            "슬라이드_순서": 9,
            "사용여부": "Y",
            "팀_품목명": "상온제품포장1팀",
            "구분": "CCP-3B",
            "CCP 공정명": "포장지 멸균",
            "위해요소": "장출혈성 대장균,\n리스테리아 모노사이토제네스",
            "한계기준": (
                "테트라: 과산화수소 농도 32~50%\n"
                "테트라: E-Beam 전류값 95%~105%\n"
                "콤비: 과산화수소 온도 250~290℃\n"
                "콤비: 분사량 350~450μn/s\n"
                "*150~250μn/s (140mL 이하 산도 높은 제품에 한함)"
            ),
            "모니터링 방법 및 주기": "[테트라] 생산 전, 후 1회 / 생산 중 1회/2시간 실시\n[콤비] 생산 시작부터 종료까지 1회/2시간 실시",
            "한계기준 이탈 시 개선조치": (
                "[테트라 - 과산화수소]\n"
                "① 생산을 중단시키고 과산화수소를 교체한 후 생산을 재개한다.(테트라)\n"
                "② 32% 미만, 50% 초과하여 멸균 생산된 제품이 있다면 폐기한다.(테트라)\n"
                "[테트라 - E-Beam]\n"
                "① 생산을 중단시키고 E-Beam을 정비 또는 교체한 후 생산을 재개한다.(테트라)\n"
                "② 95% 미만, 105% 초과하여 멸균 생산된 제품이 있다면 폐기한다.(테트라)\n"
                "[콤비 - 온도 및 분사량]\n"
                "① 생산을 중단시키고 관련 설비(온도, 분사)를 점검한 후 생산을 재개한다.(콤비)\n"
                "② 온도 250℃ 미만, 290℃ 초과하여 멸균 생산된 제품이 있다면 폐기한다.(콤비)\n"
                "③ 분사량 150, 350μn/s 미만, 250, 450μn/s 초과하여 멸균 생산된 제품이 있다면 폐기한다.(콤비)"
            ),
            "슬라이드 하단 주석": "*콤비 분사량 150~250μn/s 기준은 140mL 이하 산도 높은 제품에 한함"
        }
    ]
    return pd.DataFrame(rows, columns=CCP_MASTER_COLUMNS)

def load_ccp_df_from_excel(uploaded_file):
    """업로드된 마스터 엑셀(.xlsx) 또는 CSV 파일에서 CCP_마스터_데이터 표를 안전하게 파싱합니다."""
    fname = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()

    if fname.endswith(".csv"):
        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
        except UnicodeDecodeError:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="cp949")
    else:
        xls = pd.ExcelFile(io.BytesIO(raw_bytes))
        target_sheet = "CCP_마스터_데이터" if "CCP_마스터_데이터" in xls.sheet_names else xls.sheet_names[0]
        probe_df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=target_sheet, header=None)
        header_row_idx = 0
        for r_i in range(min(10, len(probe_df))):
            row_joined = " ".join(str(v) for v in probe_df.iloc[r_i].tolist() if pd.notna(v))
            if "팀_품목명" in row_joined or ("한계기준" in row_joined and "위해요소" in row_joined):
                header_row_idx = r_i
                break
        raw_df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=target_sheet, header=header_row_idx)

    col_rename = {}
    for col in raw_df.columns:
        c_str = str(col).strip()
        if "슬라이드_순서" in c_str or "순서" == c_str:
            col_rename[col] = "슬라이드_순서"
        elif "사용여부" in c_str:
            col_rename[col] = "사용여부"
        elif "팀_품목명" in c_str or "부서" in c_str:
            col_rename[col] = "팀_품목명"
        elif c_str == "구분" or c_str.startswith("구분"):
            col_rename[col] = "구분"
        elif "공정명" in c_str or c_str == "CCP":
            col_rename[col] = "CCP 공정명"
        elif "위해요소" in c_str:
            col_rename[col] = "위해요소"
        elif "한계기준" in c_str and "이탈" not in c_str and "개선" not in c_str:
            col_rename[col] = "한계기준"
        elif "모니터링" in c_str:
            col_rename[col] = "모니터링 방법 및 주기"
        elif "개선조치" in c_str or "이탈" in c_str:
            col_rename[col] = "한계기준 이탈 시 개선조치"
        elif "주석" in c_str or "비고" in c_str:
            col_rename[col] = "슬라이드 하단 주석"

    norm_df = raw_df.rename(columns=col_rename)
    for req_c in CCP_MASTER_COLUMNS:
        if req_c not in norm_df.columns:
            norm_df[req_c] = "Y" if req_c == "사용여부" else (1 if req_c == "슬라이드_순서" else "")

    norm_df = norm_df[CCP_MASTER_COLUMNS].copy()
    norm_df["팀_품목명"] = norm_df["팀_품목명"].fillna("").astype(str).str.strip()
    norm_df["구분"] = norm_df["구분"].fillna("").astype(str).str.strip()
    norm_df = norm_df[(norm_df["팀_품목명"] != "") | (norm_df["구분"] != "")].reset_index(drop=True)

    for c in CCP_MASTER_COLUMNS:
        if c == "슬라이드_순서":
            norm_df[c] = pd.to_numeric(norm_df[c], errors="coerce").fillna(99).astype(int)
        elif c == "사용여부":
            norm_df[c] = norm_df[c].fillna("Y").astype(str).str.strip().str.upper()
            norm_df[c] = norm_df[c].apply(lambda x: "N" if x == "N" else "Y")
        else:
            norm_df[c] = norm_df[c].fillna("").astype(str).str.strip()

    return norm_df

def export_ccp_df_to_excel_bytes(ccp_df):
    """현재 앱의 CCP 마스터 데이터프레임을 서식이 적용된 엑셀(.xlsx) 바이너리로 내보냅니다."""
    out = io.BytesIO()
    if not OPENPYXL_AVAILABLE:
        return ccp_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "CCP_마스터_데이터"

    navy_fill = XlPatternFill("solid", fgColor="1E3A5F")
    slate_fill = XlPatternFill("solid", fgColor="334E68")
    zebra_fill = XlPatternFill("solid", fgColor="F8FAFC")
    white_fill = XlPatternFill("solid", fgColor="FFFFFF")
    thin = XlSide(style="thin", color="CBD5E1")
    border_all = XlBorder(left=thin, right=thin, top=thin, bottom=thin)

    ws.merge_cells("A1:J1")
    ws["A1"] = "연세유업 아산공장 분기별 HACCP 정기교육 — 팀·품목별 CCP 모니터링 마스터 기준표"
    ws["A1"].font = XlFont(name="맑은 고딕", size=13, bold=True, color="FFFFFF")
    ws["A1"].fill = navy_fill
    ws["A1"].alignment = XlAlignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 32

    ws.merge_cells("A2:J2")
    ws["A2"] = "※ [슬라이드_순서]와 [팀_품목명]이 동일한 행은 한 슬라이드 표에 자동 병합되며, [사용여부]가 'Y'인 행만 반영됩니다."
    ws["A2"].font = XlFont(name="맑은 고딕", size=9.5, color="334155")
    ws["A2"].fill = XlPatternFill("solid", fgColor="E2E8F0")
    ws["A2"].alignment = XlAlignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 22

    ws.row_dimensions[3].height = 28
    for c_i, col_name in enumerate(CCP_MASTER_COLUMNS, start=1):
        cell = ws.cell(row=3, column=c_i, value=col_name)
        cell.font = XlFont(name="맑은 고딕", size=10, bold=True, color="FFFFFF")
        cell.fill = slate_fill
        cell.alignment = XlAlignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_all

    for r_idx, (_, row) in enumerate(ccp_df.iterrows(), start=4):
        s_ord = int(row.get("슬라이드_순서", 1) or 1)
        bg = zebra_fill if s_ord % 2 == 0 else white_fill
        max_ln = 1
        for c_i, col_name in enumerate(CCP_MASTER_COLUMNS, start=1):
            val = row.get(col_name, "")
            c = ws.cell(row=r_idx, column=c_i, value=val)
            c.border = border_all
            c.fill = bg
            is_center = c_i in (1, 2, 4, 5)
            c.alignment = XlAlignment(horizontal="center" if is_center else "left", vertical="center", wrap_text=True)
            c.font = XlFont(name="맑은 고딕", size=9.5, bold=(c_i in (1, 3, 4, 5)), color="1E293B")
            if isinstance(val, str):
                ln_cnt = sum(max(1, len(line) // 36 + 1) for line in val.split("\n")) if c_i == 9 else len(val.split("\n"))
                max_ln = max(max_ln, ln_cnt)
        ws.row_dimensions[r_idx].height = max(44, min(210, max_ln * 15 + 14))

    widths = [13, 10, 32, 12, 16, 23, 34, 24, 66, 28]
    for c_i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(c_i)].width = w
    ws.freeze_panes = "D4"

    wb.save(out)
    out.seek(0)
    return out.getvalue()

def build_ccp_part2_slides_from_df(ccp_df, dialogue_mode=True):
    """마스터 데이터프레임에서 사용여부 'Y'인 행들을 팀별로 묶어 PART 02 간지 + 6열 CCP_MATRIX 슬라이드를 생성합니다."""
    active_df = ccp_df[ccp_df["사용여부"].astype(str).str.upper() != "N"].copy()
    if active_df.empty:
        return []

    active_df["슬라이드_순서"] = pd.to_numeric(active_df["슬라이드_순서"], errors="coerce").fillna(99).astype(int)
    active_df = active_df.sort_values(by=["슬라이드_순서"], kind="mergesort")

    part2_slides = []
    div_script = (
        "진행자: 자, 이제 두 번째 파트로 넘어가서 현장 실무자분들과 각 공정 CCP 모니터링 담당자분들이 무결점으로 숙지하셔야 할 부서별 한계기준과 이탈 시 즉각 조치 매뉴얼을 하나씩 짚어보겠습니다.\n"
        "파트너: 네! 각 팀의 살균·멸균 온도, 여과망 규격, 금속검출 기준과 이상 발생 시 행동 요령이 모두 담겨 있으니 본인 소속 공정 기준을 더욱 집중해서 확인해 주세요!"
        if dialogue_mode else
        "자, 이제 두 번째 파트로 넘어가서 각 부서별 CCP 모니터링 담당자분들이 반드시 무결점으로 준수하셔야 할 한계기준과 이탈 시 즉각 조치 매뉴얼을 팀별로 상세히 살펴보겠습니다."
    )
    part2_slides.append({
        "layout": "PART_DIVIDER",
        "type": "BODY",
        "part_badge": "PART 02",
        "title": "CCP 모니터링 담당자 교육",
        "subtitle": "부서별 한계기준 및 이상 발생 시 즉각 조치 매뉴얼 (무결점 준수 사항)",
        "content": "",
        "cards": [],
        "table_headers": [],
        "table_rows": [],
        "bottom_summary": "",
        "script": div_script
    })

    grouped_keys = []
    seen = set()
    for _, r in active_df.iterrows():
        key = (int(r["슬라이드_순서"]), str(r["팀_품목명"]).strip())
        if key not in seen and key[1]:
            seen.add(key)
            grouped_keys.append(key)

    headers_6col = ["구분", "CCP", "위해요소", "한계기준", "모니터링 방법 및 주기", "한계기준 이탈 시 개선조치"]

    for s_ord, team_name in grouped_keys:
        sub_rows = active_df[(active_df["슬라이드_순서"] == s_ord) & (active_df["팀_품목명"].str.strip() == team_name)]
        t_rows = []
        notes_collected = []
        script_segments = []

        for _, r in sub_rows.iterrows():
            c_code = str(r.get("구분", "")).strip()
            c_proc = str(r.get("CCP 공정명", "")).strip()
            c_haz = str(r.get("위해요소", "")).strip()
            c_lim = str(r.get("한계기준", "")).strip()
            c_mon = str(r.get("모니터링 방법 및 주기", "")).strip()
            c_act = str(r.get("한계기준 이탈 시 개선조치", "")).strip()
            c_note = str(r.get("슬라이드 하단 주석", "")).strip()

            t_rows.append([c_code, c_proc, c_haz, c_lim, c_mon, c_act])
            if c_note and c_note not in notes_collected:
                notes_collected.append(c_note)

            lim_flat = c_lim.replace("\n", ", ")
            mon_flat = c_mon.replace("\n", " ")
            act_flat = c_act.replace("\n", " ")
            if dialogue_mode:
                script_segments.append(
                    f"진행자: {team_name}의 {c_code} {c_proc} 공정입니다. 관리해야 할 위해요소는 {c_haz.replace(chr(10), ' ')}이며, 한계기준은 {lim_flat}입니다. 모니터링은 {mon_flat} 주기로 실시합니다.\n"
                    f"파트너: 만약 한계기준을 이탈하면 어떻게 조치해야 하나요?\n"
                    f"진행자: 이탈 발생 시 개선조치 요령은 다음과 같습니다. {act_flat}"
                )
            else:
                script_segments.append(
                    f"{team_name}의 {c_code} {c_proc} 공정입니다. 위해요소는 {c_haz.replace(chr(10), ' ')}이며, 한계기준은 {lim_flat}입니다. "
                    f"모니터링은 {mon_flat}로 진행하며, 한계기준 이탈 시에는 {act_flat}"
                )

        note_joined = " / ".join(notes_collected)
        if note_joined:
            if dialogue_mode:
                script_segments.append(f"파트너: 아울러 {note_joined} 기준도 함께 숙지해 주시기 바랍니다.")
            else:
                script_segments.append(f"참고로 {note_joined} 사항도 꼭 기억해 주시기 바랍니다.")

        part2_slides.append({
            "layout": "CCP_MATRIX",
            "type": "BODY",
            "title": f"{team_name} CCP 모니터링 담당자",
            "subtitle": "",
            "content": "",
            "cards": [],
            "table_headers": headers_6col,
            "table_rows": t_rows,
            "bottom_summary": note_joined,
            "banner_prefix": "적용 기준",
            "script": "\n".join(script_segments)
        })

    return part2_slides

def get_default_haccp_part1_slides(dialogue_mode=True):
    """별도 주제가 없는 분기에 원클릭으로 사용할 수 있는 표준 HACCP 개요 PART 1 슬라이드 4장입니다."""
    return [
        {
            "layout": "SPLIT_VISUAL",
            "type": "BODY",
            "title": "HACCP의 정의: 사전 예방적 안전관리체계",
            "subtitle": "",
            "content": "",
            "cards": [
                {
                    "header": "HA (위해요소분석)",
                    "sub": "",
                    "metric": "사전 위해 예측",
                    "body": "- 원료와 제조 공정에서 발생 가능한 생물학적·화학적·물리적 위해요소를 사전에 과학적으로 예측하고 파악하는 단계"
                },
                {
                    "header": "CCP (중요관리점)",
                    "sub": "",
                    "metric": "필수 중점 제어",
                    "body": "- 파악된 위해요소를 예방·제어하거나 허용 수준 이하로 감소시킬 수 있는 핵심 공정이나 단계를 지정하여 집중 관리"
                }
            ],
            "table_headers": [],
            "table_rows": [],
            "bottom_summary": "식품을 만드는 전 과정에서 위해요인 발생 여건을 사전에 차단하여 안전하고 깨끗한 제품을 공급하는 시스템적 규정입니다.",
            "visual_prompt": "Isometric 3D technical illustration of a dairy food safety system showing biological, chemical, and physical hazard analysis shields connected to a pasteurization critical control point monitor, strictly no text or letters",
            "script": (
                "진행자: 먼저 첫 번째 파트로 HACCP의 기본 개념부터 짚어볼까요? 해썹은 크게 위해요소분석인 HA와 중요관리점인 CCP 두 축으로 이루어져 있습니다.\n"
                "파트너: 네! 원료 입고부터 제조·가공·보관·유통까지 발생할 수 있는 생물학적, 화학적, 물리적 위해요소를 미리 과학적으로 분석하고, 이를 제어할 수 있는 핵심 공정을 중요관리점으로 지정해 사전 차단하는 예방 시스템이죠!"
                if dialogue_mode else
                "먼저 첫 번째 파트로 HACCP의 기본 정의를 살펴보겠습니다. 해썹은 원료와 공정에서 발생 가능한 생물학적, 화학적, 물리적 위해요소를 미리 파악하는 위해요소분석 HA와, 이를 허용 수준 이하로 제어하는 중요관리점 CCP로 구성된 사전 예방적 식품안전 관리체계입니다."
            )
        },
        {
            "layout": "SPLIT_VISUAL",
            "type": "BODY",
            "title": "글로벌 표준 안전 관리 체계 및 적용 대상",
            "subtitle": "",
            "content": "",
            "cards": [
                {
                    "header": "국제기구 및 선진국 권장",
                    "sub": "",
                    "metric": "Codex·WHO·FAO",
                    "body": "- 전 세계적으로 가장 효과적이고 효율적인 식품 안전 관리 체계로 인정\n- 미국, 일본, 유럽연합 및 국제기구(Codex, WHO, FAO)에서 모든 식품에 적용 권장"
                },
                {
                    "header": "국내 주요 식품 영업장 적용",
                    "sub": "",
                    "metric": "전 업종 확대",
                    "body": "- 식품제조·가공업, 건강기능식품제조업, 집단급식소, 식품냉동·냉장업 등 제조부터 유통·접객 전반에 적용"
                }
            ],
            "table_headers": [],
            "table_rows": [],
            "bottom_summary": "HACCP은 국내를 넘어 전 세계가 공통으로 인정하는 글로벌 식품 안전의 표준 언어입니다.",
            "visual_prompt": "Isometric 3D illustration of a global food safety standard network connecting a clean modern dairy plant, cold chain logistics truck, and quality laboratory around a globe, strictly no text or letters",
            "script": (
                "진행자: 해썹은 우리나라뿐만 아니라 국제식품규격위원회 코덱스와 세계보건기구, 미국, 유럽연합 등 전 세계가 가장 효과적인 식품안전 체계로 인정하고 있죠.\n"
                "파트너: 맞습니다. 국내에서도 우리 같은 식품제조·가공업은 물론 유가공, 건강기능식품, 냉동·냉장업까지 폭넓게 적용되어 국민 먹거리 안전을 지키고 있습니다."
                if dialogue_mode else
                "해썹은 미국, 일본, 유럽연합과 코덱스, WHO 등 국제기구에서도 적극 권장하는 세계 표준 안전 관리 체계이며, 국내에서도 식품제조·가공업 전반에 폭넓게 적용되고 있습니다."
            )
        },
        {
            "layout": "CARDS_3COL",
            "type": "BODY",
            "title": "식품 HACCP의 도입 효과 (업체 측면)",
            "subtitle": "",
            "content": "",
            "cards": [
                {
                    "header": "체계적 자율 위생관리",
                    "sub": "",
                    "metric": "자율 관리 확립",
                    "body": "- 기존의 수동적 관리에서 벗어나 현장이 스스로 위해요소를 점검·통제하는 체계적인 자율 위생관리 시스템 확립"
                },
                {
                    "header": "안전성 및 효율성 극대화",
                    "sub": "",
                    "metric": "핵심 공정 집중",
                    "body": "- 예상 위해요인을 과학적으로 규명·제어하여 안전성 확보\n- 위해 발생 가능 단계에 역량을 집중하여 관리 효율성 극대화"
                },
                {
                    "header": "불량 감소 및 경제성 확보",
                    "sub": "",
                    "metric": "클레임·폐기 저감",
                    "body": "- 장기적으로 제품 불량률, 소비자 불만, 반품 및 폐기량 감소로 고객 신뢰도와 경제적 이익 동시 확보"
                }
            ],
            "table_headers": [],
            "table_rows": [],
            "bottom_summary": "중요 공정에 관리 역량을 집중함으로써 제품 안전성 확보는 물론 불량·폐기 저감 효과를 함께 거둘 수 있습니다.",
            "visual_prompt": "",
            "script": (
                "진행자: 현장에서 해썹 기준을 철저히 지키면 우리 공장과 작업자에게 어떤 실질적인 효과가 돌아올까요?\n"
                "파트너: 모든 단계를 막연하게 관리하는 대신 위해가 발생할 수 있는 핵심 단계에 집중하니까 관리 효율성이 훨씬 높아지고요, 무엇보다 이물이나 미생물 사고로 인한 반품과 폐기량을 획기적으로 줄여 고객 신뢰를 지킬 수 있습니다!"
                if dialogue_mode else
                "해썹을 현장에 정착시키면 자율적인 위생관리 체계가 확립되고, 위해 발생 가능성이 높은 핵심 단계에 집중하여 관리 효율성이 극대화되며, 제품 불량과 반품·폐기 감소로 직결됩니다."
            )
        },
        {
            "layout": "SELF_AUDIT_2X2",
            "type": "BODY",
            "title": "HACCP 적용 추진 12절차 (7원칙 포함)",
            "subtitle": "",
            "content": "",
            "cards": [
                {
                    "header": "준비 1~5단계 (기반 구축)",
                    "sub": "",
                    "metric": "",
                    "body": "[V] 1. HACCP 팀 구성  /  2. 제품설명서 작성\n[V] 3. 용도 확인  /  4. 공정흐름도 작성\n[V] 5. 공정흐름도 현장 확인"
                },
                {
                    "header": "원칙 1~2 (6~7단계: 위해분석·CCP 결정)",
                    "sub": "",
                    "metric": "",
                    "body": "[V] 6. 위해요소 분석 (원칙 1)\n[V] 7. 중요관리점(CCP) 결정 (원칙 2)"
                },
                {
                    "header": "원칙 3~5 (8~10단계: 한계기준·모니터링·개선)",
                    "sub": "",
                    "metric": "",
                    "body": "[V] 8. 한계기준(CL) 설정 (원칙 3)\n[V] 9. 모니터링 체계 확립 (원칙 4)\n[V] 10. 개선조치 방법 수립 (원칙 5)"
                },
                {
                    "header": "원칙 6~7 (11~12단계: 검증 및 문서화)",
                    "sub": "",
                    "metric": "",
                    "body": "[V] 11. 검증 절차 및 방법 수립 (원칙 6)\n[V] 12. 문서화 및 기록 유지 방법 설정 (원칙 7)"
                }
            ],
            "table_headers": [],
            "table_rows": [],
            "bottom_summary": "오늘 PART 2에서 다룰 내용은 7원칙 중 '한계기준·모니터링·개선조치·기록유지'의 현장 무결점 실행입니다.",
            "visual_prompt": "",
            "script": (
                "진행자: 해썹 시스템은 준비 5단계와 핵심 7원칙을 합쳐 총 12절차로 운영됩니다. 특히 8단계부터 12단계까지가 현장에서 매일 실행하시는 한계기준 준수, 모니터링, 개선조치, 그리고 기록 유지입니다.\n"
                "파트너: 맞습니다! 아무리 기준서가 훌륭해도 현장에서 모니터링 주기를 놓치거나 이탈 시 개선조치가 즉시 이루어지지 않으면 무용지물이 되니까요. 바로 이어지는 PART 2에서 우리 공장 부서별 실행 기준을 정확히 확인해 보겠습니다!"
                if dialogue_mode else
                "해썹은 준비 5단계와 7원칙을 합친 12절차로 구성됩니다. 그중에서도 현장 담당자분들이 매일 수행하시는 한계기준 확인, 정시 모니터링, 이탈 시 즉각적인 개선조치와 기록 유지가 시스템의 핵심 꽃이라고 할 수 있습니다."
            )
        }
    ]

def load_default_leader_photos_from_repo():
    photos = {}
    role_map = {
        "생산본부": ["생산본부장", "생산본부", "본부장", "공장장", "leader1", "1_"],
        "유제품생산부문": ["유제품생산부문장", "유제품부문장", "유제품", "leader2", "2_"],
        "상온제품생산부문": ["상온제품생산부문장", "상온부문장", "상온", "leader3", "3_"],
        "품질안전부문": ["품질안전부문장", "품질부문장", "품질안전", "품질", "오재필", "어성현", "leader4", "4_"]
    }

    for root_dir, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for fname in sorted(files):
            lower_f = fname.lower()
            if lower_f.endswith((".png", ".jpg", ".jpeg", ".webp")):
                full_p = os.path.join(root_dir, fname)
                for dept_key, kw_list in role_map.items():
                    if dept_key not in photos and any(kw.lower() in lower_f for kw in kw_list):
                        try:
                            with open(full_p, "rb") as rf:
                                photos[dept_key] = rf.read()
                        except Exception:
                            pass
    return photos

def extract_text_and_Media_from_pptx(file_obj):
    file_bytes = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()
    prs = Presentation(io.BytesIO(file_bytes))
    full_text = []
    extracted_images = []

    for idx, slide in enumerate(prs.slides):
        slide_texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    txt = paragraph.text.strip()
                    if txt:
                        slide_texts.append(txt)
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE or hasattr(shape, "image"):
                try:
                    blob = shape.image.blob
                    im = Image.open(io.BytesIO(blob))
                    if im.width >= 90 and im.height >= 90:
                        extracted_images.append({
                            "slide_idx": idx,
                            "left": int(shape.left or 0),
                            "top": int(shape.top or 0),
                            "width": im.width,
                            "height": im.height,
                            "bytes": blob
                        })
                except Exception:
                    pass
        if slide_texts:
            full_text.append(f"[슬라이드 {idx+1}]\n" + "\n".join(slide_texts))

    return "\n\n".join(full_text), extracted_images

def parse_leader_pptx_text_only(file_obj):
    raw_text, _ = extract_text_and_Media_from_pptx(file_obj)
    texts = {
        "생산본부": "",
        "유제품생산부문": "",
        "상온제품생산부문": "",
        "품질안전부문": ""
    }
    lines = [l.strip() for l in raw_text.split("\n") if l.strip() and not l.startswith("[슬라이드") and "당부말씀" not in l]
    current_key = None
    for line in lines:
        if "생산본부" in line and "부문" not in line:
            current_key = "생산본부"
            continue
        elif "유제품생산부문" in line:
            current_key = "유제품생산부문"
            continue
        elif "상온제품생산부문" in line:
            current_key = "상온제품생산부문"
            continue
        elif "품질안전부문" in line:
            current_key = "품질안전부문"
            continue
        if current_key:
            texts[current_key] = (texts[current_key] + " " + line).strip()

    return texts

def extract_pages_from_pdf(pdf_bytes):
    if not PYMUPDF_AVAILABLE:
        raise RuntimeError("PyMuPDF 라이브러리가 설치되지 않았습니다.")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_info = []
    for page_idx in range(len(doc)):
        page = doc.load_page(page_idx)
        pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2))
        img_bytes = pix.tobytes("png")
        text = page.get_text("text").strip()
        pages_info.append({
            "page_num": page_idx + 1,
            "image_bytes": img_bytes,
            "text": text
        })
    doc.close()
    return pages_info

def build_inline_video_part(video_path):
    raw_size = os.path.getsize(video_path)
    if raw_size <= 15 * 1024 * 1024:
        with open(video_path, "rb") as rf:
            return types.Part.from_bytes(data=rf.read(), mime_type="video/mp4")

    ffmpeg_bin = get_ffmpeg_binary()
    compressed_mp4 = video_path + "_slim.mp4"
    compressed_mp3 = video_path + "_slim.mp3"
    try:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vf", "fps=0.5,scale=640:-2",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
                "-ac", "1", "-ar", "16000", "-b:a", "32k",
                compressed_mp4
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180
        )
        if os.path.exists(compressed_mp4) and os.path.getsize(compressed_mp4) <= 18 * 1024 * 1024:
            with open(compressed_mp4, "rb") as rf:
                return types.Part.from_bytes(data=rf.read(), mime_type="video/mp4")

        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
                compressed_mp3
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120
        )
        if os.path.exists(compressed_mp3):
            with open(compressed_mp3, "rb") as rf:
                return types.Part.from_bytes(data=rf.read(), mime_type="audio/mpeg")
    finally:
        for p in (compressed_mp4, compressed_mp3):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    raise RuntimeError("동영상 용량이 너무 커서 인라인 변환에 실패했습니다.")

# ==========================================
# [7] 슬라이드 내용 맞춤형 시각 도면 생성 엔진 (gemini-3.1-flash-image 직결)
# ==========================================
def build_tailored_visual_prompt(slide_obj, fallback_topic=""):
    base_vp = str(slide_obj.get("visual_prompt", "")).strip()
    s_title = str(slide_obj.get("title", fallback_topic)).strip()
    cards = slide_obj.get("cards", [])
    card_summary = []
    for c in cards[:3]:
        h_txt = str(c.get("header", "")).strip()
        b_txt = str(c.get("body", "")).replace("\n", " ").strip()[:80]
        if h_txt or b_txt:
            card_summary.append(f"[{h_txt}: {b_txt}]")
    joined_cards = " / ".join(card_summary)

    return (
        f"Slide Topic: {s_title}. "
        f"Key Elements to visually depict together in one coherent scene: {joined_cards}. "
        f"Visual Direction: {base_vp}"
    )

def generate_procedural_infographic(slide_obj, theme_mode, custom_font_paths=None):
    w, h = 840, 760
    is_light = "10월" in theme_mode
    bg_col = (238, 244, 252) if is_light else (13, 25, 43)
    accent = (2, 132, 199) if is_light else (16, 185, 129)
    sub_accent = (30, 64, 175) if is_light else (56, 189, 248)
    ink = (30, 41, 59) if is_light else (226, 232, 240)
    card_fill = (255, 255, 255) if is_light else (19, 36, 62)

    img = Image.new("RGB", (w, h), bg_col)
    draw = ImageDraw.Draw(img)

    for gx in range(0, w, 35):
        draw.line([(gx, 0), (gx, h)], fill=(216, 228, 242) if is_light else (22, 40, 68), width=1)
    for gy in range(0, h, 35):
        draw.line([(0, gy), (w, gy)], fill=(216, 228, 242) if is_light else (22, 40, 68), width=1)

    f_head = load_pil_font("연세제목체", 27, is_bold=True, custom_font_paths=custom_font_paths)
    f_desc = load_pil_font("연세본문체", 20, is_bold=False, custom_font_paths=custom_font_paths)

    s_title = str(slide_obj.get("title", "핵심 위생 관리 도해")).strip()
    cards = slide_obj.get("cards", [])

    draw.rounded_rectangle([(45, 36), (w - 45, 112)], radius=14, fill=sub_accent)
    draw_autofit_textbox(
        draw,
        f"핵심 공정·위생 도해 | {s_title}",
        (65, 44, w - 65, 104),
        "연세제목체",
        max_font_size=27,
        min_font_size=15,
        fill=(255, 255, 255),
        is_bold=True,
        custom_font_paths=custom_font_paths,
        align="center",
        valign="center"
    )

    node_items = cards[:3] if cards else [{"header": s_title, "body": slide_obj.get("content", ""), "metric": "HACCP"}]
    n_cnt = len(node_items)
    start_y = 148
    box_h = 165 if n_cnt == 3 else 220
    gap_y = 26

    for idx_n, item in enumerate(node_items):
        ny1 = start_y + idx_n * (box_h + gap_y)
        ny2 = ny1 + box_h
        nx1, nx2 = 55, w - 55

        draw.rounded_rectangle([(nx1 + 4, ny1 + 4), (nx2 + 4, ny2 + 4)], radius=18, fill=(203, 213, 225) if is_light else (6, 12, 24))
        draw.rounded_rectangle([(nx1, ny1), (nx2, ny2)], radius=18, fill=card_fill, outline=accent, width=3)

        ic_cx, ic_cy, ic_r = nx1 + 72, (ny1 + ny2) // 2, 44
        draw.ellipse([(ic_cx - ic_r, ic_cy - ic_r), (ic_cx + ic_r, ic_cy + ic_r)], fill=accent, outline=sub_accent, width=3)
        num_str = f"0{idx_n + 1}"
        nb = draw.textbbox((0, 0), num_str, font=f_head)
        draw.text((ic_cx - (nb[2] - nb[0]) // 2, ic_cy - 16), num_str, font=f_head, fill=(255, 255, 255))

        h_str = str(item.get("header", f"핵심 요소 {idx_n + 1}")).strip()
        m_str = str(item.get("metric", "")).strip()
        title_line = f"{h_str}  [{m_str}]" if m_str else h_str
        draw_autofit_textbox(
            draw,
            title_line,
            (nx1 + 138, ny1 + 16, nx2 - 22, ny1 + 56),
            "연세제목체",
            max_font_size=24,
            min_font_size=14,
            fill=sub_accent if is_light else (52, 211, 153),
            is_bold=True,
            custom_font_paths=custom_font_paths,
            valign="center"
        )

        raw_b = str(item.get("body", "")).replace("•", "-").strip()
        draw_autofit_textbox(
            draw,
            raw_b,
            (nx1 + 138, ny1 + 62, nx2 - 22, ny2 - 14),
            "연세본문체",
            max_font_size=21,
            min_font_size=12,
            fill=ink,
            is_bold=False,
            custom_font_paths=custom_font_paths,
            valign="center"
        )

        if idx_n < n_cnt - 1:
            mid_x = w // 2
            draw.line([(mid_x, ny2), (mid_x, ny2 + gap_y)], fill=sub_accent, width=4)

    draw.rounded_rectangle([(55, h - 78), (w - 55, h - 28)], radius=10, fill=(224, 242, 254) if is_light else (6, 78, 59), outline=accent, width=2)
    foot_txt = "YONSEI DAIRY FOOD SAFETY VISUAL ARCHITECTURE"
    fb = draw.textbbox((0, 0), foot_txt, font=f_desc)
    draw.text(((w - (fb[2] - fb[0])) // 2, h - 65), foot_txt, font=f_desc, fill=sub_accent if is_light else (255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def generate_ai_illustration(slide_obj, fallback_topic, theme_style, openai_key="", gemini_key="", custom_font_paths=None):
    tailored_prompt = build_tailored_visual_prompt(slide_obj, fallback_topic=fallback_topic)
    style_prefix = (
        "Generate a clean isometric 3D food factory hygiene & equipment technical illustration on a soft light architectural blueprint background, "
        "showing the exact equipment, facility layout, and hygiene actions described below. "
        "Full view centered inside frame with generous margins, strictly NO text, NO letters, NO numbers inside the image. "
        if "10월" in theme_style else
        "Generate a modern dark navy cybernetic isometric 3D food safety engineering illustration with glowing emerald and cyan accents, "
        "showing the exact equipment, facility layout, and hygiene actions described below. "
        "Full view centered inside frame with generous margins, strictly NO text, NO letters, NO numbers inside the image. "
    )
    full_prompt = style_prefix + tailored_prompt

    if gemini_key:
        client = get_genai_client(gemini_key)
        candidate_models = [
            VISUAL_OMNI_MODEL,
            "gemini-3.1-flash-lite-image",
            "gemini-2.5-flash-image"
        ]
        for img_model in candidate_models:
            for retry_idx in range(2):
                try:
                    resp = client.models.generate_content(
                        model=img_model,
                        contents=full_prompt,
                        config=types.GenerateContentConfig(
                            response_modalities=["TEXT", "IMAGE"]
                        )
                    )
                    if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                        for part in resp.candidates[0].content.parts:
                            if part.inline_data and part.inline_data.data:
                                data_val = part.inline_data.data
                                return base64.b64decode(data_val) if isinstance(data_val, str) else data_val
                    break
                except Exception as e:
                    if "429" in str(e) and retry_idx == 0:
                        time.sleep(3)
                        continue
                    break

    if openai_key:
        try:
            headers = {"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"}
            payload = {
                "model": "dall-e-3",
                "prompt": full_prompt,
                "n": 1,
                "size": "1024x1024",
                "response_format": "b64_json"
            }
            r = requests.post("https://api.openai.com/v1/images/generations", headers=headers, json=payload, timeout=35)
            if r.status_code == 200:
                b64_str = r.json()["data"][0]["b64_json"]
                return base64.b64decode(b64_str)
        except Exception:
            pass

    return generate_procedural_infographic(slide_obj, theme_style, custom_font_paths=custom_font_paths)

# ==========================================
# [8] 초자연 성우 엔진 및 오프닝·연도 자동 보정기
# ==========================================
def _split_script_chunks(text, max_chars=2600):
    lines = re.split(r'\n+|(?<=[.!?。])\s+', text.strip())
    chunks, cur = [], ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if len(cur) + len(line) + 1 <= max_chars:
            cur = f"{cur}\n{line}".strip() if cur else line
        else:
            if cur:
                chunks.append(cur)
            cur = line
    if cur:
        chunks.append(cur)
    return chunks if chunks else [text[:max_chars]]

def _pcm_or_wav_to_mp3(raw_audio_bytes, mime_type, output_path, speed_rate=1.0):
    tmp_wav = output_path + "_raw.wav"
    try:
        if (mime_type and "wav" in mime_type.lower()) or raw_audio_bytes[:4] == b"RIFF":
            with open(tmp_wav, "wb") as wf:
                wf.write(raw_audio_bytes)
        else:
            with wave.open(tmp_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(raw_audio_bytes)

        ffmpeg_bin = get_ffmpeg_binary()
        cmd = [ffmpeg_bin, "-y", "-i", tmp_wav]
        safe_spd = max(0.85, min(1.25, float(speed_rate)))
        if abs(safe_spd - 1.0) >= 0.02:
            cmd.extend(["-filter:a", f"atempo={safe_spd:.2f}"])
        cmd.extend(["-acodec", "libmp3lame", "-q:a", "2", output_path])

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 300
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass

def _auto_convert_to_two_speaker(script_text):
    if "진행자:" in script_text or "파트너:" in script_text:
        return script_text
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', script_text.strip()) if s.strip()]
    if len(sents) <= 1:
        return f"진행자: {script_text}"
    lines = []
    for idx, s in enumerate(sents):
        spk = "진행자" if idx % 2 == 0 else "파트너"
        lines.append(f"{spk}: {s}")
    return "\n".join(lines)

def enforce_opening_greeting(slides_data, dialogue_mode=True):
    """첫 번째 슬라이드(slides_data[0])의 첫 문장을 항상 '안녕하십니까, 식품안전팀 곽정혁입니다.'로 고정합니다."""
    if not slides_data:
        return slides_data

    first_sc = str(slides_data[0].get("script", "")).strip()
    compact_head = re.sub(r'[\s,!\.]', '', first_sc[:85])
    has_kwak = ("식품안전팀곽정혁입니다" in compact_head)

    greeting_regex = re.compile(
        r'^(네[,\s]*)?(안녕하십니까|안녕하세요|반갑습니다)[,!\.\s]*'
        r'(연세유업\s*아산공장\s*임직원\s*여러분[,!\.\s]*)?'
        r'(품질안전부문\s*)?식품안전팀\s*곽정혁\s*(주임\s*)?입니다[,!\.\s]*'
    )
    generic_hello_regex = re.compile(r'^(네[,\s]*)?(안녕하십니까|안녕하세요|반갑습니다)[,!\.\s]*')

    if dialogue_mode:
        if first_sc.startswith("파트너:"):
            slides_data[0]["script"] = f"진행자: {MANDATORY_OPENING_LINE}\n{first_sc}"
        elif first_sc.startswith("진행자:"):
            after_tag = first_sc[len("진행자:"):].strip()
            if has_kwak:
                after_tag = greeting_regex.sub("", after_tag).strip()
            else:
                after_tag = generic_hello_regex.sub("", after_tag).strip()
            slides_data[0]["script"] = f"진행자: {MANDATORY_OPENING_LINE} {after_tag}".strip()
        else:
            cleaned = greeting_regex.sub("", first_sc).strip() if has_kwak else generic_hello_regex.sub("", first_sc).strip()
            slides_data[0]["script"] = f"진행자: {MANDATORY_OPENING_LINE} {cleaned}".strip()
    else:
        solo_sc = re.sub(r'^(진행자|파트너)\s*:\s*', '', first_sc).strip()
        if has_kwak:
            solo_sc = greeting_regex.sub("", solo_sc).strip()
        else:
            solo_sc = generic_hello_regex.sub("", solo_sc).strip()
        slides_data[0]["script"] = f"{MANDATORY_OPENING_LINE} {solo_sc}".strip()

    return slides_data

def enforce_edu_year_consistency(slides_data, edu_year_num, edu_month_num, custom_ym_label=None):
    """표지(COVER) 및 슬라이드 내 교육 시기 연도 오기입을 입력한 기준 연도로 일괄 교정합니다."""
    if not slides_data:
        return slides_data

    ym_label = custom_ym_label or f"{edu_year_num}년 {edu_month_num:02d}월"
    wrong_ym_pattern = re.compile(rf"20\d{{2}}\s*년\s*0?{int(edu_month_num)}\s*월")
    correct_ym_text = f"{edu_year_num}년 {edu_month_num}월"
    wrong_yq_pattern = re.compile(r"20\d{2}\s*년\s*([1-4])\s*분기")

    for s in slides_data:
        s["edu_ym_label"] = ym_label
        lay = s.get("layout", "")

        if lay == "COVER":
            for field in ("title", "subtitle", "content"):
                if s.get(field):
                    s[field] = re.sub(r"20\d{2}\s*년", f"{edu_year_num}년", str(s[field]))

        for field in ("title", "subtitle", "script"):
            if s.get(field):
                txt_val = wrong_ym_pattern.sub(correct_ym_text, str(s[field]))
                txt_val = wrong_yq_pattern.sub(rf"{edu_year_num}년 \1분기", txt_val)
                s[field] = txt_val

    return slides_data

def create_natural_tts_audio(script_text, output_path, tts_config, return_meta=False):
    """
    1순위: 유료 Gemini Native TTS (남성 진행자 고정 2인 대화 & 남성 단독 성우 지원)
    2순위: OpenAI TTS (남성 중심 보이스)
    3순위: Microsoft Edge Neural TTS (남성 중심 신경망 보이스)
    """
    clean_script = re.sub(r'[\*\#\[\]]', ' ', str(script_text)).strip()
    if not clean_script:
        clean_script = "진행자: 다음 화면의 핵심 기준을 함께 확인해 보겠습니다."

    engine = tts_config.get("engine", "Gemini TTS")
    gemini_key = tts_config.get("gemini_key", GEMINI_API_KEY).strip()
    gemini_voice = tts_config.get("gemini_voice", "Puck")
    gemini_partner_voice = tts_config.get("gemini_partner_voice", "Kore")
    gemini_dialogue = tts_config.get("gemini_dialogue", True)
    openai_key = tts_config.get("openai_key", "").strip()
    openai_voice = tts_config.get("openai_voice", "echo")
    openai_model = tts_config.get("openai_model", "gpt-4o-mini-tts")
    edge_voice = tts_config.get("edge_voice", "ko-KR-InJoonNeural")
    edge_pitch = tts_config.get("edge_pitch", "+0Hz")
    speed_rate = float(tts_config.get("speed", 1.00))
    err_memo = ""

    if "Gemini" in engine and gemini_key:
        client = get_genai_client(gemini_key)
        tts_models = [
            "gemini-2.5-flash-preview-tts",
            "gemini-2.5-pro-preview-tts"
        ]

        if gemini_dialogue:
            dialogue_script = _auto_convert_to_two_speaker(clean_script)
            tts_input_text = (
                "아래 대본을 실제 인기 라디오나 사내 식품안전 교육 방송에서 남성 메인 진행자(식품안전팀 곽정혁)와 보조 파트너가 마주 앉아 생동감 있게 대화하듯 자연스러운 한국어 구어체 호흡으로 읽어주세요:\n\n"
                + dialogue_script
            )
            speech_cfg = types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=[
                        types.SpeakerVoiceConfig(
                            speaker="진행자",
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=gemini_voice)
                            )
                        ),
                        types.SpeakerVoiceConfig(
                            speaker="파트너",
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=gemini_partner_voice)
                            )
                        )
                    ]
                )
            )
        else:
            solo_clean = clean_script.replace("진행자:", "").replace("파트너:", "").strip()
            tts_input_text = (
                "실제 사내 위생·HACCP 전문 남성 강사(식품안전팀 곽정혁)가 현장 임직원들과 친근하게 눈을 맞추며 이야기하듯 자연스러운 한국어 구어체 억양과 호흡으로 읽어주세요:\n\n"
                + solo_clean
            )
            speech_cfg = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=gemini_voice)
                )
            )

        for gm_name in tts_models:
            for retry_i in range(2):
                try:
                    resp = client.models.generate_content(
                        model=gm_name,
                        contents=tts_input_text,
                        config=types.GenerateContentConfig(
                            response_modalities=["AUDIO"],
                            speech_config=speech_cfg
                        )
                    )
                    if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                        for part in resp.candidates[0].content.parts:
                            if part.inline_data and part.inline_data.data:
                                raw_b = base64.b64decode(part.inline_data.data) if isinstance(part.inline_data.data, str) else part.inline_data.data
                                m_type = getattr(part.inline_data, "mime_type", "audio/pcm")
                                if _pcm_or_wav_to_mp3(raw_b, m_type, output_path, speed_rate=speed_rate):
                                    mode_tag = f"NotebookLM 2인 대화 (남성진행 {gemini_voice}+파트너 {gemini_partner_voice})" if gemini_dialogue else f"남성 단독 ({gemini_voice})"
                                    meta = {"used_engine": f"Gemini Native TTS ({gm_name} · {mode_tag})", "warning": ""}
                                    return (output_path, meta) if return_meta else output_path
                    break
                except Exception as g_ex:
                    err_memo = f"{gm_name}: {str(g_ex)[:140]}"
                    if "429" in str(g_ex) and retry_i == 0:
                        time.sleep(3)
                        continue
                    break

    plain_script = re.sub(r'(진행자|파트너)\s*:\s*', '', clean_script).strip()
    if "OpenAI" in engine and openai_key:
        headers = {"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"}
        chunks = _split_script_chunks(plain_script, max_chars=2600)
        models_to_try = [openai_model, "tts-1-hd"] if openai_model == "gpt-4o-mini-tts" else [openai_model]

        for m_try in models_to_try:
            safe_voice = openai_voice if (m_try == "gpt-4o-mini-tts" or openai_voice not in ("ash", "coral", "sage", "ballad", "verse")) else "echo"
            audio_parts, chunk_ok = [], True
            for ch_txt in chunks:
                payload = {"model": m_try, "input": ch_txt, "voice": safe_voice, "response_format": "mp3", "speed": speed_rate}
                if m_try == "gpt-4o-mini-tts":
                    payload["instructions"] = "실제 사내 위생교육 전문 남성 강사처럼 자연스럽고 생동감 있는 한국어 구어체로 대화하듯 말하세요."
                try:
                    resp = requests.post("https://api.openai.com/v1/audio/speech", headers=headers, json=payload, timeout=90)
                    if resp.status_code == 400 and "speed" in payload:
                        payload.pop("speed", None)
                        resp = requests.post("https://api.openai.com/v1/audio/speech", headers=headers, json=payload, timeout=90)
                    if resp.status_code == 200 and len(resp.content) > 300:
                        audio_parts.append(resp.content)
                    else:
                        err_memo = f"HTTP {resp.status_code}"
                        chunk_ok = False
                        break
                except Exception as ex:
                    err_memo = str(ex)
                    chunk_ok = False
                    break
            if chunk_ok and audio_parts:
                with open(output_path, "wb") as f:
                    for part_bytes in audio_parts:
                        f.write(part_bytes)
                meta = {"used_engine": f"OpenAI TTS ({m_try} / {safe_voice})", "warning": ""}
                return (output_path, meta) if return_meta else output_path

    if EDGE_TTS_AVAILABLE:
        try:
            pct = int(round((speed_rate - 1.0) * 100))
            rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"

            async def _save_edge():
                if edge_pitch and edge_pitch != "+0Hz":
                    try:
                        comm = edge_tts.Communicate(plain_script, voice=edge_voice, rate=rate_str, pitch=edge_pitch)
                        await comm.save(output_path)
                        return
                    except TypeError:
                        pass
                comm = edge_tts.Communicate(plain_script, voice=edge_voice, rate=rate_str)
                await comm.save(output_path)

            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_save_edge())
            finally:
                loop.close()

            if os.path.exists(output_path) and os.path.getsize(output_path) > 500:
                warn_txt = f"선택 엔진 응답 오류({err_memo})로 남성 신경망 성우({edge_voice})로 전환되었습니다." if "Edge" not in engine else ""
                meta = {"used_engine": f"Edge Neural TTS ({edge_voice})", "warning": warn_txt}
                return (output_path, meta) if return_meta else output_path
        except Exception as edge_ex:
            err_memo = f"{err_memo} | {edge_ex}"

    tts = gTTS(text=plain_script, lang="ko", slow=False)
    tts.save(output_path)
    meta = {"used_engine": "Google 기본 TTS", "warning": err_memo}
    return (output_path, meta) if return_meta else output_path

# ==========================================
# [9] Full HD (1920x1080) 고해상도 슬라이드 렌더링 엔진 (테두리 무결점 & 통일형 스마트 폰트)
# ==========================================
def paste_image_contain(base_img, img_bytes, box_coords, bg_color=(248, 250, 252)):
    x1, y1, x2, y2 = box_coords
    target_w = max(10, x2 - x1)
    target_h = max(10, y2 - y1)
    try:
        src = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        contained = ImageOps.contain(src, (target_w, target_h), method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), bg_color)
        offset_x = (target_w - contained.width) // 2
        offset_y = (target_h - contained.height) // 2
        canvas.paste(contained, (offset_x, offset_y))
        base_img.paste(canvas, (x1, y1))
        return True
    except Exception:
        return False

def paste_circular_avatar(base_img, photo_bytes, center_x, center_y, radius, border_color, border_width=6):
    draw = ImageDraw.Draw(base_img)
    diam = radius * 2
    if photo_bytes:
        try:
            avatar = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
            avatar = ImageOps.fit(avatar, (diam, diam), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))
            mask = Image.new("L", (diam, diam), 0)
            m_draw = ImageDraw.Draw(mask)
            m_draw.ellipse((0, 0, diam, diam), fill=255)
            base_img.paste(avatar, (center_x - radius, center_y - radius), mask)
            draw.ellipse(
                [(center_x - radius, center_y - radius), (center_x + radius, center_y + radius)],
                outline=border_color,
                width=border_width
            )
            return True
        except Exception:
            pass
    return False

def draw_background_grid_hd(draw, width, height, theme_mode):
    if "10월" in theme_mode:
        draw.rectangle([(0, 0), (width, height)], fill=(244, 247, 251))
        for x in range(0, width, 36):
            draw.line([(x, 0), (x, height)], fill=(224, 232, 243), width=1)
        for y in range(0, height, 36):
            draw.line([(0, y), (width, y)], fill=(224, 232, 243), width=1)
        for x in range(0, width, 180):
            draw.line([(x, 0), (x, height)], fill=(203, 216, 235), width=1)
        for y in range(0, height, 180):
            draw.line([(0, y), (width, y)], fill=(203, 216, 235), width=1)
    else:
        draw.rectangle([(0, 0), (width, height)], fill=(9, 17, 30))
        for x in range(0, width, 54):
            draw.line([(x, 0), (x, height)], fill=(16, 30, 52), width=1)
        for y in range(0, height, 54):
            draw.line([(0, y), (width, y)], fill=(16, 30, 52), width=1)
        draw.rectangle([(26, 26), (width - 26, height - 26)], outline=(16, 185, 129), width=3)
        draw.rectangle([(36, 36), (width - 36, height - 36)], outline=(6, 95, 70), width=1)

def draw_card_frame_with_header(draw, box_coords, header_h, card_bg_col, header_bg_col, border_col, border_w=3, radius=18, is_light=True):
    """
    카드 상단 소제목 바가 외곽 둥근 테두리를 덮어 잘라먹지 않도록
    배경 -> 상단 곡률 맞춘 헤더 바 -> 구분선 -> 최상단 외곽 둥근 테두리 순서로 깔끔하게 렌더링합니다.
    """
    x1, y1, x2, y2 = box_coords
    shadow_col = (212, 222, 235) if is_light else (4, 9, 18)
    draw.rounded_rectangle([(x1 + 4, y1 + 5), (x2 + 4, y2 + 5)], radius=radius, fill=shadow_col)
    draw.rounded_rectangle([(x1, y1), (x2, y2)], radius=radius, fill=card_bg_col)
    if header_h > 0:
        draw.rounded_rectangle([(x1, y1), (x2, y1 + header_h)], radius=radius, fill=header_bg_col)
        if header_h > radius:
            draw.rectangle([(x1, y1 + header_h - radius), (x2, y1 + header_h)], fill=header_bg_col)
        div_col = (147, 197, 253) if is_light else border_col
        draw.line([(x1 + 2, y1 + header_h), (x2 - 2, y1 + header_h)], fill=div_col, width=2)
    draw.rounded_rectangle([(x1, y1), (x2, y2)], radius=radius, fill=None, outline=border_col, width=border_w)

def _is_redundant_metric(header_str, metric_str):
    if not metric_str:
        return True
    nm = re.sub(r'[\s\.\-_:\(\)\[\]]', '', str(metric_str)).upper()
    nh = re.sub(r'[\s\.\-_:\(\)\[\]]', '', str(header_str)).upper()
    return (not nm) or (nm in nh)

def create_slide_image_hd(slide_data, slide_idx, total_slides, output_path, font_config, theme_mode, leader_photos=None):
    width, height = 1920, 1080

    if slide_data.get("custom_image_bytes"):
        img = Image.open(io.BytesIO(slide_data["custom_image_bytes"])).convert("RGB")
        img = ImageOps.contain(img, (width, height), method=Image.Resampling.LANCZOS)
        bg_canvas = Image.new("RGB", (width, height), (255, 255, 255))
        bg_canvas.paste(img, ((width - img.width) // 2, (height - img.height) // 2))
        bg_canvas.save(output_path, quality=95)
        return output_path

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font_name = font_config.get("title_font", "연세제목체")
    body_font_name = font_config.get("body_font", "연세본문체")
    custom_paths = font_config.get("custom_paths", {})

    f_quote = load_pil_font(title_font_name, 64, is_bold=True, custom_font_paths=custom_paths)
    f_badge_dept = load_pil_font(title_font_name, 21, is_bold=True, custom_font_paths=custom_paths)
    f_badge_role = load_pil_font(title_font_name, 27, is_bold=True, custom_font_paths=custom_paths)

    layout = slide_data.get("layout", "SPLIT_VISUAL")
    is_light = "10월" in theme_mode
    leader_photos = leader_photos or {}

    # 1) 당부말씀 슬라이드 (상단 1 + 하단 3부문장 통일 폰트 & Auto-Fit)
    if layout in ("INTRO_1TOP_3BOT", "INTRO_4GRID"):
        draw.rectangle([(0, 0), (width, height)], fill=(244, 246, 250))
        title_txt = slide_data.get("title", "월간 위생교육 전 당부말씀")
        draw_autofit_textbox(
            draw,
            title_txt,
            (62, 26, 1858, 104),
            title_font_name,
            max_font_size=48,
            min_font_size=26,
            fill=(15, 23, 42),
            is_bold=True,
            custom_font_paths=custom_paths,
            valign="center"
        )

        cards = slide_data.get("cards", [])
        top_card = cards[0] if len(cards) > 0 else {"header": "생산본부", "sub": "생산본부장", "body": ""}

        tx1, ty1, tx2, ty2 = 60, 114, 1860, 400
        red_col = (220, 38, 38)
        draw.rounded_rectangle([(tx1 + 4, ty1 + 5), (tx2 + 4, ty2 + 5)], radius=20, fill=(215, 222, 232))
        draw.rounded_rectangle([(tx1, ty1), (tx2, ty2)], radius=20, fill=(255, 255, 255), outline=(218, 226, 236), width=3)
        draw.rounded_rectangle([(tx1, ty1), (tx1 + 15, ty2)], radius=7, fill=red_col)

        cx_top, cy_top, r_top = tx1 + 115, (ty1 + ty2) // 2, 78
        has_top_photo = paste_circular_avatar(img, leader_photos.get("생산본부"), cx_top, cy_top, r_top, red_col, border_width=6)

        dept_top = top_card.get("header", "생산본부")
        role_top = top_card.get("sub", "생산본부장")
        if has_top_photo:
            draw.text((tx1 + 212, cy_top - 32), dept_top, font=f_badge_dept, fill=(100, 116, 139))
            draw.text((tx1 + 212, cy_top - 2), role_top, font=f_badge_role, fill=(15, 23, 42))
            divider_x = tx1 + 375
        else:
            draw.ellipse([(cx_top - r_top, cy_top - r_top), (cx_top + r_top, cy_top + r_top)], fill=(255, 255, 255), outline=red_col, width=6)
            b1 = draw.textbbox((0, 0), dept_top, font=f_badge_dept)
            b2 = draw.textbbox((0, 0), role_top, font=f_badge_role)
            draw.text((cx_top - (b1[2] - b1[0]) // 2, cy_top - 28), dept_top, font=f_badge_dept, fill=(100, 116, 139))
            draw.text((cx_top - (b2[2] - b2[0]) // 2, cy_top + 4), role_top, font=f_badge_role, fill=(15, 23, 42))
            divider_x = tx1 + 230

        draw.line([(divider_x, ty1 + 32), (divider_x, ty2 - 32)], fill=(226, 232, 240), width=3)
        draw.text((divider_x + 18, ty1 + 16), "“", font=f_quote, fill=(203, 213, 225))

        draw_autofit_textbox(
            draw,
            top_card.get("body", ""),
            (divider_x + 70, ty1 + 22, tx2 - 32, ty2 - 20),
            body_font_name,
            max_font_size=26,
            min_font_size=12,
            fill=(30, 41, 59),
            is_bold=False,
            custom_font_paths=custom_paths,
            valign="center",
            line_spacing_ratio=0.34
        )

        bottom_defaults = [
            ("유제품생산부문", "유제품생산부문장"),
            ("상온제품생산부문", "상온제품생산부문장"),
            ("품질안전부문", "품질안전부문장")
        ]
        navy_col = (15, 62, 124)
        card_w = 576
        gap_x = 36
        by1, by2 = 424, 1044

        # 하단 3부문장 카드 글자 크기 통일 계산
        bot_raw_sizes = []
        for i in range(3):
            c_data = cards[i + 1] if (i + 1) < len(cards) else {}
            bx1_tmp = 60 + i * (card_w + gap_x)
            sz_i, _ = compute_best_font_size(
                draw,
                c_data.get("body", ""),
                (bx1_tmp + 34, by1 + 156, bx1_tmp + card_w - 28, by2 - 22),
                body_font_name,
                max_font_size=25,
                min_font_size=12,
                custom_font_paths=custom_paths,
                line_spacing_ratio=0.34
            )
            bot_raw_sizes.append(sz_i)
        bot_unified_sizes = unify_sibling_font_sizes(bot_raw_sizes, max_spread=2)

        for i in range(3):
            bx1 = 60 + i * (card_w + gap_x)
            bx2 = bx1 + card_w
            def_dept, def_role = bottom_defaults[i]
            c_data = cards[i + 1] if (i + 1) < len(cards) else {}
            dept_str = c_data.get("header", def_dept)
            role_str = c_data.get("sub", def_role)
            body_str = c_data.get("body", "")

            draw.rounded_rectangle([(bx1 + 4, by1 + 5), (bx2 + 4, by2 + 5)], radius=20, fill=(215, 222, 232))
            draw.rounded_rectangle([(bx1, by1), (bx2, by2)], radius=20, fill=(255, 255, 255), outline=(218, 226, 236), width=3)
            draw.rounded_rectangle([(bx1, by1), (bx1 + 14, by2)], radius=7, fill=navy_col)

            cx_b, cy_b, r_b = bx1 + 84, by1 + 76, 52
            has_b_photo = paste_circular_avatar(img, leader_photos.get(def_dept), cx_b, cy_b, r_b, navy_col, border_width=5)
            if not has_b_photo:
                draw.ellipse([(cx_b - r_b, cy_b - r_b), (cx_b + r_b, cy_b + r_b)], fill=(255, 255, 255), outline=navy_col, width=5)
                short_tag = "유제품" if "유제품" in dept_str else ("상온" if "상온" in dept_str else "품질")
                bb_tag = draw.textbbox((0, 0), short_tag, font=f_badge_dept)
                draw.text((cx_b - (bb_tag[2] - bb_tag[0]) // 2, cy_b - 12), short_tag, font=f_badge_dept, fill=navy_col)

            draw.text((bx1 + 154, by1 + 38), dept_str, font=f_badge_dept, fill=(100, 116, 139))
            draw_autofit_textbox(
                draw,
                role_str,
                (bx1 + 154, by1 + 66, bx2 - 72, by1 + 116),
                title_font_name,
                max_font_size=29,
                min_font_size=18,
                fill=(15, 23, 42),
                is_bold=True,
                custom_font_paths=custom_paths,
                valign="center",
                max_lines=1
            )
            draw.text((bx2 - 68, by1 + 20), "“", font=f_quote, fill=(203, 213, 225))
            draw.line([(bx1 + 32, by1 + 142), (bx2 - 32, by1 + 142)], fill=(235, 240, 246), width=2)

            draw_autofit_textbox(
                draw,
                body_str,
                (bx1 + 34, by1 + 156, bx2 - 28, by2 - 22),
                body_font_name,
                max_font_size=bot_unified_sizes[i],
                min_font_size=11,
                fill=(45, 55, 72),
                is_bold=False,
                custom_font_paths=custom_paths,
                valign="top",
                line_spacing_ratio=0.34
            )

        img.save(output_path, quality=95)
        return output_path

    # 2) 이벤트 안내 고정 양식 슬라이드 (전 항목 잘림 방지)
    if layout == "OUTRO_EVENT":
        draw_background_grid_hd(draw, width, height, "10월 스타일")

        draw.rectangle([(72, 78), (1848, 1002)], outline=(30, 41, 59), width=3)
        draw.rectangle([(82, 88), (1838, 992)], outline=(100, 116, 139), width=2)

        cx1, cy1, cx2, cy2 = 240, 144, 1680, 936
        draw.rectangle([(cx1 + 12, cy1 + 12), (cx2 + 12, cy2 + 12)], fill=(203, 213, 225))
        draw.rectangle([(cx1, cy1), (cx2, cy2)], fill=(255, 255, 255), outline=(30, 41, 59), width=3)

        ev_month = slide_data.get("event_month", "11월")
        ev_ranks = slide_data.get("event_ranks", "11번째, 41번째, 71번째")
        ev_prize_hi = slide_data.get("event_prize_highlight", "10,000원")
        ev_prize_rest = slide_data.get("event_prize_rest", " 상당의 커피 기프티콘 증정")
        ev_closing = slide_data.get("event_closing", "많은 관심과 적극적인 참여 부탁드립니다.")

        main_t = slide_data.get("title", f"{ev_month} 위생교육 이벤트 안내")
        draw_autofit_textbox(
            draw,
            main_t,
            (cx1 + 80, cy1 + 58, cx2 - 80, cy1 + 158),
            title_font_name,
            max_font_size=68,
            min_font_size=36,
            fill=(15, 23, 42),
            is_bold=True,
            custom_font_paths=custom_paths,
            align="center",
            valign="center",
            max_lines=1
        )

        sub_t = slide_data.get("subtitle", f"마지막으로 {ev_month} 위생교육 이벤트 안내입니다!")
        draw_autofit_textbox(
            draw,
            sub_t,
            (cx1 + 80, cy1 + 168, cx2 - 80, cy1 + 232),
            title_font_name,
            max_font_size=31,
            min_font_size=20,
            fill=(100, 116, 139),
            is_bold=True,
            custom_font_paths=custom_paths,
            align="center",
            valign="center",
            max_lines=1
        )

        bar_x1, bar_x2 = 360, 1560
        bar_h = 110
        bar_ys = [412, 566, 720]
        f_ev_row = load_pil_font(title_font_name, 36, is_bold=True, custom_font_paths=custom_paths)

        for idx_b, by in enumerate(bar_ys):
            draw.rounded_rectangle([(bar_x1, by), (bar_x2, by + bar_h)], radius=14, fill=(248, 250, 252))
            draw.rounded_rectangle([(bar_x1, by), (bar_x1 + 12, by + bar_h)], radius=6, fill=(30, 41, 59))

            ic_x, ic_y = bar_x1 + 62, by + 30
            if idx_b == 0:
                draw.rounded_rectangle([(ic_x, ic_y), (ic_x + 42, ic_y + 50)], radius=6, fill=(71, 85, 105))
                draw.rectangle([(ic_x + 10, ic_y - 6), (ic_x + 32, ic_y + 6)], fill=(30, 41, 59))
                draw.line([(ic_x + 10, ic_y + 26), (ic_x + 18, ic_y + 36), (ic_x + 32, ic_y + 18)], fill=(255, 255, 255), width=4)
            elif idx_b == 1:
                draw.rectangle([(ic_x, ic_y + 15), (ic_x + 44, ic_y + 50)], fill=(71, 85, 105))
                draw.rectangle([(ic_x - 3, ic_y + 5), (ic_x + 47, ic_y + 18)], fill=(51, 65, 85))
                draw.line([(ic_x + 22, ic_y + 5), (ic_x + 22, ic_y + 50)], fill=(255, 255, 255), width=4)
            else:
                draw.ellipse([(ic_x + 12, ic_y), (ic_x + 36, ic_y + 24)], fill=(71, 85, 105))
                draw.rounded_rectangle([(ic_x, ic_y + 30), (ic_x + 48, ic_y + 45)], radius=6, fill=(71, 85, 105))

            tx_start = bar_x1 + 142
            ty_text = by + 33
            if idx_b == 0:
                seg1 = f"{ev_month}은 만점자 중 순번 "
                seg2 = ev_ranks
                seg3 = " 분에게"
                total_seg_w = draw.textbbox((0, 0), seg1 + seg2 + seg3, font=f_ev_row)[2]
                row_f = f_ev_row if total_seg_w <= (bar_x2 - tx_start - 24) else load_pil_font(title_font_name, 30, is_bold=True, custom_font_paths=custom_paths)
                draw.text((tx_start, ty_text), seg1, font=row_f, fill=(30, 41, 59))
                w1 = draw.textbbox((0, 0), seg1, font=row_f)[2]
                draw.text((tx_start + w1, ty_text), seg2, font=row_f, fill=(220, 38, 38))
                w2 = draw.textbbox((0, 0), seg2, font=row_f)[2]
                draw.text((tx_start + w1 + w2, ty_text), seg3, font=row_f, fill=(30, 41, 59))
            elif idx_b == 1:
                seg1 = ev_prize_hi
                seg2 = ev_prize_rest
                draw.text((tx_start, ty_text), seg1, font=f_ev_row, fill=(220, 38, 38))
                w1 = draw.textbbox((0, 0), seg1, font=f_ev_row)[2]
                draw.text((tx_start + w1, ty_text), seg2, font=f_ev_row, fill=(30, 41, 59))
            else:
                draw_autofit_textbox(
                    draw,
                    ev_closing,
                    (tx_start, by + 18, bar_x2 - 24, by + bar_h - 18),
                    title_font_name,
                    max_font_size=36,
                    min_font_size=20,
                    fill=(30, 41, 59),
                    is_bold=True,
                    custom_font_paths=custom_paths,
                    valign="center"
                )

        img.save(output_path, quality=95)
        return output_path

    # 공통 테마 컬러 세팅 (다크모드 카드 헤더 배경색 분리로 소제목 영역 가독성 확보)
    draw_background_grid_hd(draw, width, height, theme_mode)
    text_main_col = (15, 23, 42) if is_light else (248, 250, 252)
    text_sub_col = (30, 41, 59) if is_light else (226, 232, 240)
    card_bg_col = (255, 255, 255) if is_light else (14, 26, 46)
    card_border_col = (30, 64, 175) if is_light else (16, 185, 129)
    slide_header_bg = (30, 58, 138) if is_light else (15, 28, 48)
    card_header_bg = (30, 58, 138) if is_light else (24, 46, 80)

    # 3) 분기 HACCP 전용 섹션 간지 슬라이드 (PART_DIVIDER - 페이지 번호 제거)
    if layout == "PART_DIVIDER":
        bx1, by1, bx2, by2 = 160, 210, 1760, 870
        draw.rounded_rectangle([(bx1 + 10, by1 + 10), (bx2 + 10, by2 + 10)], radius=28, fill=(203, 213, 225) if is_light else (5, 10, 20))
        draw.rounded_rectangle([(bx1, by1), (bx2, by2)], radius=28, fill=card_bg_col)
        draw.rounded_rectangle([(bx1, by1), (bx2, by1 + 26)], radius=12, fill=card_border_col)
        draw.rounded_rectangle([(bx1, by1), (bx2, by2)], radius=28, fill=None, outline=card_border_col, width=5)

        p_badge = slide_data.get("part_badge", "PART 02")
        draw.rounded_rectangle([(790, by1 + 92), (1130, by1 + 168)], radius=36, fill=(30, 58, 138) if is_light else (6, 95, 70), outline=card_border_col, width=2)
        draw_autofit_textbox(
            draw,
            p_badge,
            (810, by1 + 98, 1110, by1 + 162),
            title_font_name,
            max_font_size=36,
            min_font_size=22,
            fill=(255, 255, 255),
            is_bold=True,
            custom_font_paths=custom_paths,
            align="center",
            valign="center"
        )

        draw_autofit_textbox(
            draw,
            slide_data.get("title", "CCP 모니터링 담당자 교육"),
            (bx1 + 90, by1 + 205, bx2 - 90, by1 + 380),
            title_font_name,
            max_font_size=68,
            min_font_size=36,
            fill=text_main_col,
            is_bold=True,
            custom_font_paths=custom_paths,
            align="center",
            valign="center"
        )

        draw.line([(540, by1 + 412), (1380, by1 + 412)], fill=card_border_col, width=4)

        draw_autofit_textbox(
            draw,
            slide_data.get("subtitle", "부서별 한계기준 및 이상 발생 시 즉각 조치 매뉴얼"),
            (bx1 + 100, by1 + 440, bx2 - 100, by2 - 65),
            body_font_name,
            max_font_size=34,
            min_font_size=20,
            fill=text_sub_col,
            is_bold=False,
            custom_font_paths=custom_paths,
            align="center",
            valign="center"
        )
        img.save(output_path, quality=95)
        return output_path

    # 4) 표지 슬라이드 (COVER - 부제목 구분선 및 전 영역 Auto-Fit)
    if layout == "COVER":
        box_x1, box_y1, box_x2, box_y2 = 110, 150, 1810, 930
        draw.rounded_rectangle([(box_x1 + 8, box_y1 + 8), (box_x2 + 8, box_y2 + 8)], radius=26, fill=(203, 213, 225) if is_light else (5, 10, 20))
        draw.rounded_rectangle([(box_x1, box_y1), (box_x2, box_y2)], radius=26, fill=card_bg_col)
        draw.rectangle([(box_x1, box_y1 + 18), (box_x1 + 30, box_y2 - 18)], fill=card_border_col)
        draw.rounded_rectangle([(box_x1, box_y1), (box_x2, box_y2)], radius=26, fill=None, outline=card_border_col, width=5)

        has_cover_vis = bool(slide_data.get("visual_bytes"))
        text_max_w = 955 if has_cover_vis else 1500

        badge_txt = "YONSEI DAIRY  |  FOOD SAFETY & HACCP EDUCATION"
        draw_autofit_textbox(
            draw,
            badge_txt,
            (box_x1 + 85, box_y1 + 62, box_x1 + 85 + text_max_w, box_y1 + 114),
            title_font_name,
            max_font_size=29,
            min_font_size=18,
            fill=(2, 132, 199) if is_light else (52, 211, 153),
            is_bold=True,
            custom_font_paths=custom_paths,
            valign="center",
            max_lines=1
        )

        main_title = slide_data.get("title", "정기 위생교육")
        draw_autofit_textbox(
            draw,
            main_title,
            (box_x1 + 85, box_y1 + 132, box_x1 + 85 + text_max_w, box_y1 + 438),
            title_font_name,
            max_font_size=66,
            min_font_size=34,
            fill=text_main_col,
            is_bold=True,
            custom_font_paths=custom_paths,
            valign="center",
            line_spacing_ratio=0.25
        )

        sub_txt = str(slide_data.get("subtitle", "") or slide_data.get("content", "")).strip()
        if sub_txt:
            sub_bg = (239, 246, 255) if is_light else (22, 42, 72)
            draw.rounded_rectangle(
                [(box_x1 + 85, box_y1 + 462), (box_x1 + 85 + text_max_w, box_y1 + 574)],
                radius=14,
                fill=sub_bg,
                outline=card_border_col,
                width=2
            )
            draw_autofit_textbox(
                draw,
                sub_txt,
                (box_x1 + 110, box_y1 + 472, box_x1 + 65 + text_max_w, box_y1 + 564),
                title_font_name,
                max_font_size=32,
                min_font_size=19,
                fill=text_sub_col,
                is_bold=True,
                custom_font_paths=custom_paths,
                valign="center"
            )

        if has_cover_vis:
            cx1, cy1, cx2, cy2 = box_x2 - 610, box_y1 + 78, box_x2 - 70, box_y1 + 618
            paste_image_contain(img, slide_data["visual_bytes"], (cx1, cy1, cx2, cy2), bg_color=(238, 244, 252) if is_light else (13, 25, 43))
            draw.rounded_rectangle([(cx1, cy1), (cx2, cy2)], radius=14, fill=None, outline=card_border_col, width=4)

        draw.line([(box_x1 + 85, box_y2 - 130), (box_x2 - 85, box_y2 - 130)], fill=card_border_col, width=3)
        ym_label = slide_data.get("edu_ym_label") or datetime.date.today().strftime('%Y년 %m월')
        footer_info = f"품질안전부문 식품안전팀 곽정혁   |   {ym_label}"
        draw_autofit_textbox(
            draw,
            footer_info,
            (box_x1 + 85, box_y2 - 106, box_x2 - 85, box_y2 - 42),
            title_font_name,
            max_font_size=30,
            min_font_size=20,
            fill=text_main_col,
            is_bold=True,
            custom_font_paths=custom_paths,
            valign="center",
            max_lines=1
        )
        img.save(output_path, quality=95)
        return output_path

    # 5) 본론 공통 상단 타이틀 바 (좌우 기준선 x = 60 ~ 1860)
    draw.rectangle([(60, 44), (1860, 150)], fill=slide_header_bg, outline=card_border_col, width=3)
    draw.rectangle([(60, 44), (82, 150)], fill=(56, 189, 248) if is_light else (16, 185, 129))
    draw_autofit_textbox(
        draw,
        slide_data.get("title", f"슬라이드 {slide_idx + 1}"),
        (108, 52, 1838, 142),
        title_font_name,
        max_font_size=47,
        min_font_size=26,
        fill=(255, 255, 255),
        is_bold=True,
        custom_font_paths=custom_paths,
        valign="center",
        max_lines=1
    )

    # 하단 배너(y = 954 ~ 1028)가 외곽 테두리(y = 1044) 안쪽에 완전히 들어오도록 본문 하단선 연동
    has_bottom_banner = bool(str(slide_data.get("bottom_summary", "")).strip())
    content_bottom_y = 936 if has_bottom_banner else 1024

    # 5-A) 분기 HACCP 전용 6열 비대칭 CCP_MATRIX 레이아웃
    if layout == "CCP_MATRIX" and slide_data.get("table_headers") and slide_data.get("table_rows"):
        headers = slide_data["table_headers"]
        rows = slide_data["table_rows"]
        table_x1, table_y1, table_x2, table_y2 = 60, 172, 1860, content_bottom_y
        total_tw = table_x2 - table_x1

        ratios = [0.08, 0.09, 0.13, 0.19, 0.13, 0.38]
        if len(headers) != 6:
            ratios = [1.0 / max(1, len(headers))] * max(1, len(headers))

        col_edges = [table_x1]
        acc_w = 0
        for idx_r, rt in enumerate(ratios):
            if idx_r == len(ratios) - 1:
                col_edges.append(table_x2)
            else:
                acc_w += int(round(total_tw * rt))
                col_edges.append(table_x1 + acc_w)

        th_h = 74
        for c_i, h_text in enumerate(headers):
            cx1, cx2 = col_edges[c_i], col_edges[c_i + 1]
            draw.rectangle([(cx1, table_y1), (cx2, table_y1 + th_h)], fill=(30, 64, 175) if is_light else (6, 78, 59), outline=card_border_col, width=3)
            draw_autofit_textbox(
                draw,
                str(h_text),
                (cx1 + 8, table_y1 + 8, cx2 - 8, table_y1 + th_h - 8),
                title_font_name,
                max_font_size=26,
                min_font_size=15,
                fill=(255, 255, 255),
                is_bold=True,
                custom_font_paths=custom_paths,
                align="center",
                valign="center"
            )

        avail_h = table_y2 - (table_y1 + th_h)
        f_probe = load_pil_font(body_font_name, 22, is_bold=False, custom_font_paths=custom_paths)
        row_weights = []
        for r_data in rows:
            max_col_lines = 2
            for c_i in range(len(headers)):
                c_txt = str(r_data[c_i]).strip() if c_i < len(r_data) else ""
                if not c_txt:
                    continue
                cw_avail = max(40, (col_edges[c_i + 1] - col_edges[c_i]) - 28)
                wrapped_cnt = len(wrap_text_by_pixel(c_txt, f_probe, cw_avail, draw))
                max_col_lines = max(max_col_lines, wrapped_cnt)
            row_weights.append(float(max_col_lines + 1.0))

        w_sum = sum(row_weights) if sum(row_weights) > 0 else len(rows)
        min_rh = min(130, avail_h // max(1, len(rows)))
        raw_heights = [max(min_rh, int(avail_h * (w / w_sum))) for w in row_weights]
        h_diff = avail_h - sum(raw_heights)
        if raw_heights:
            largest_i = max(range(len(raw_heights)), key=lambda k: raw_heights[k])
            raw_heights[largest_i] = max(70, raw_heights[largest_i] + h_diff)

        # 동일 표 내 텍스트 열(2~5열) 폰트 통일성 확보
        detail_best_sizes = []
        probe_ry = table_y1 + th_h
        for r_i, r_data in enumerate(rows):
            ry1_p = probe_ry
            ry2_p = table_y2 if r_i == len(rows) - 1 else (ry1_p + raw_heights[r_i])
            probe_ry = ry2_p
            for c_i in range(2, len(headers)):
                c_txt = str(r_data[c_i]).strip() if c_i < len(r_data) else ""
                if c_txt:
                    cx1_p, cx2_p = col_edges[c_i], col_edges[c_i + 1]
                    sz_c, _ = compute_best_font_size(
                        draw,
                        c_txt,
                        (cx1_p + 15, ry1_p + 10, cx2_p - 15, ry2_p - 10),
                        title_font_name if c_i == 3 else body_font_name,
                        max_font_size=25,
                        min_font_size=12,
                        is_bold=(c_i == 3),
                        custom_font_paths=custom_paths,
                        line_spacing_ratio=0.28
                    )
                    detail_best_sizes.append(sz_c)
        unified_tbl_max = min(detail_best_sizes) + 2 if detail_best_sizes else 24
        unified_tbl_max = max(18, min(25, unified_tbl_max))

        cur_ry = table_y1 + th_h
        for r_i, r_data in enumerate(rows):
            ry1 = cur_ry
            ry2 = table_y2 if r_i == len(rows) - 1 else (ry1 + raw_heights[r_i])
            cur_ry = ry2
            row_bg = (255, 255, 255) if (is_light and r_i % 2 == 0) else ((239, 246, 255) if is_light else (17, 32, 56))

            for c_i in range(len(headers)):
                cx1, cx2 = col_edges[c_i], col_edges[c_i + 1]
                cell_txt = str(r_data[c_i]) if c_i < len(r_data) else ""
                cell_bg = row_bg
                cell_fg = text_sub_col
                is_b = False
                c_align = "left"

                if c_i == 0:
                    is_b = True
                    c_align = "center"
                    if "B" in cell_txt.upper():
                        cell_bg = (220, 252, 231) if is_light else (6, 78, 59)
                        cell_fg = (22, 101, 52) if is_light else (167, 243, 208)
                    elif "P" in cell_txt.upper():
                        cell_bg = (219, 234, 254) if is_light else (30, 58, 138)
                        cell_fg = (30, 64, 175) if is_light else (191, 219, 254)
                    else:
                        cell_fg = text_main_col
                elif c_i == 1:
                    is_b = True
                    c_align = "center"
                    cell_fg = text_main_col
                elif c_i == 3:
                    is_b = True
                    cell_fg = (185, 28, 28) if is_light else (252, 165, 165)
                elif c_i in (2, 4):
                    c_align = "center"

                draw.rectangle([(cx1, ry1), (cx2, ry2)], fill=cell_bg, outline=card_border_col, width=2)
                pad_x = 10 if c_i in (0, 1) else 15
                target_max_sz = 26 if c_i in (0, 1) else unified_tbl_max
                draw_autofit_textbox(
                    draw,
                    cell_txt,
                    (cx1 + pad_x, ry1 + 10, cx2 - pad_x, ry2 - 10),
                    title_font_name if is_b else body_font_name,
                    max_font_size=target_max_sz,
                    min_font_size=11,
                    fill=cell_fg,
                    is_bold=is_b,
                    custom_font_paths=custom_paths,
                    align=c_align,
                    valign="center",
                    line_spacing_ratio=0.28
                )

    elif layout == "TABLE_MATRIX" and slide_data.get("table_headers") and slide_data.get("table_rows"):
        headers = slide_data["table_headers"]
        rows = slide_data["table_rows"]
        col_cnt = max(1, len(headers))
        table_x1, table_y1, table_x2, table_y2 = 60, 174, 1860, content_bottom_y
        col_w = (table_x2 - table_x1) // col_cnt

        th_h = 80
        for c_i, h_text in enumerate(headers):
            cx1 = table_x1 + c_i * col_w
            cx2 = table_x2 if c_i == col_cnt - 1 else (cx1 + col_w)
            draw.rectangle([(cx1, table_y1), (cx2, table_y1 + th_h)], fill=(30, 64, 175) if is_light else (6, 78, 59), outline=card_border_col, width=3)
            draw_autofit_textbox(
                draw,
                str(h_text),
                (cx1 + 18, table_y1 + 10, cx2 - 18, table_y1 + th_h - 10),
                title_font_name,
                max_font_size=29,
                min_font_size=16,
                fill=(255, 255, 255),
                is_bold=True,
                custom_font_paths=custom_paths,
                align="center" if c_i == 0 else "left",
                valign="center"
            )

        row_cnt = max(1, len(rows))
        avail_h = table_y2 - (table_y1 + th_h)
        row_h = avail_h // row_cnt

        cell_sizes = []
        for r_i, r_data in enumerate(rows):
            ry1_p = table_y1 + th_h + r_i * row_h
            ry2_p = table_y2 if r_i == row_cnt - 1 else (ry1_p + row_h)
            for c_i in range(1, col_cnt):
                cell_txt = str(r_data[c_i]).strip() if c_i < len(r_data) else ""
                if cell_txt:
                    cx1_p = table_x1 + c_i * col_w
                    cx2_p = table_x2 if c_i == col_cnt - 1 else (cx1_p + col_w)
                    sz_p, _ = compute_best_font_size(
                        draw,
                        cell_txt,
                        (cx1_p + 18, ry1_p + 10, cx2_p - 18, ry2_p - 10),
                        body_font_name,
                        max_font_size=28,
                        min_font_size=13,
                        custom_font_paths=custom_paths
                    )
                    cell_sizes.append(sz_p)
        unified_cell_sz = min(cell_sizes) if cell_sizes else 27

        for r_i, r_data in enumerate(rows):
            ry1 = table_y1 + th_h + r_i * row_h
            ry2 = table_y2 if r_i == row_cnt - 1 else (ry1 + row_h)
            row_bg = (255, 255, 255) if (is_light and r_i % 2 == 0) else ((238, 244, 252) if is_light else (17, 32, 56))
            for c_i in range(col_cnt):
                cx1 = table_x1 + c_i * col_w
                cx2 = table_x2 if c_i == col_cnt - 1 else (cx1 + col_w)
                cell_txt = str(r_data[c_i]) if c_i < len(r_data) else ""
                draw.rectangle([(cx1, ry1), (cx2, ry2)], fill=row_bg, outline=card_border_col, width=2)
                draw_autofit_textbox(
                    draw,
                    cell_txt,
                    (cx1 + 18, ry1 + 10, cx2 - 18, ry2 - 10),
                    title_font_name if c_i == 0 else body_font_name,
                    max_font_size=28 if c_i == 0 else unified_cell_sz,
                    min_font_size=12,
                    fill=text_main_col if c_i == 0 else text_sub_col,
                    is_bold=(c_i == 0),
                    custom_font_paths=custom_paths,
                    align="center" if c_i == 0 else "left",
                    valign="center"
                )

    elif layout == "SPLIT_VISUAL" or slide_data.get("visual_bytes"):
        vx1, vy1, vx2, vy2 = 60, 174, 915, content_bottom_y
        draw.rounded_rectangle([(vx1 + 4, vy1 + 5), (vx2 + 4, vy2 + 5)], radius=18, fill=(212, 222, 235) if is_light else (4, 9, 18))
        draw.rounded_rectangle([(vx1, vy1), (vx2, vy2)], radius=18, fill=card_bg_col)

        v_bytes = slide_data.get("visual_bytes")
        if not v_bytes:
            v_bytes = generate_procedural_infographic(slide_data, theme_mode, custom_font_paths=custom_paths)

        inner_pad = 16
        paste_image_contain(
            img,
            v_bytes,
            (vx1 + inner_pad, vy1 + inner_pad, vx2 - inner_pad, vy2 - inner_pad),
            bg_color=(238, 244, 252) if is_light else (13, 25, 43)
        )
        draw.rounded_rectangle([(vx1, vy1), (vx2, vy2)], radius=18, fill=None, outline=card_border_col, width=4)

        cards = slide_data.get("cards", [])
        if not cards:
            cards = [{"header": "핵심 위생 관리 포인트", "body": slide_data.get("content", "")}]
        rx1, rx2 = 945, 1860
        c_cnt = min(len(cards), 3)
        gap = 20
        total_cards_h = content_bottom_y - 174
        card_h = (total_cards_h - gap * (max(1, c_cnt) - 1)) // max(1, c_cnt)
        hdr_band_h = 70 if c_cnt <= 2 else 62

        # 우측 카드들 간 소제목 & 본문 폰트 크기 통일 계산
        split_hdr_sizes = []
        split_body_sizes = []
        for i, c_item in enumerate(cards[:c_cnt]):
            cy1_p = 174 + i * (card_h + gap)
            cy2_p = cy1_p + card_h
            h_str = str(c_item.get("header", f"핵심 기준 {i+1}")).strip()
            m_str = str(c_item.get("metric", "")).strip()
            has_m = not _is_redundant_metric(h_str, m_str)
            h_right_p = (rx2 - 250) if has_m else (rx2 - 26)
            hsz, _ = compute_best_font_size(
                draw,
                h_str,
                (rx1 + 36, cy1_p + 10, max(rx1 + 220, h_right_p), cy1_p + hdr_band_h - 8),
                title_font_name,
                max_font_size=31,
                min_font_size=20,
                is_bold=True,
                custom_font_paths=custom_paths
            )
            split_hdr_sizes.append(hsz)

            bsz, _ = compute_best_font_size(
                draw,
                c_item.get("body", ""),
                (rx1 + 36, cy1_p + hdr_band_h + 14, rx2 - 28, cy2_p - 16),
                body_font_name,
                max_font_size=29 if c_cnt <= 2 else 27,
                min_font_size=14,
                custom_font_paths=custom_paths,
                line_spacing_ratio=0.34
            )
            split_body_sizes.append(bsz)

        uni_hdr_sizes = unify_sibling_font_sizes(split_hdr_sizes, max_spread=2)
        uni_body_sizes = unify_sibling_font_sizes(split_body_sizes, max_spread=2)

        for i, c_item in enumerate(cards[:c_cnt]):
            cy1 = 174 + i * (card_h + gap)
            cy2 = cy1 + card_h

            draw.rounded_rectangle([(rx1 + 4, cy1 + 5), (rx2 + 4, cy2 + 5)], radius=16, fill=(212, 222, 235) if is_light else (4, 9, 18))
            draw.rounded_rectangle([(rx1, cy1), (rx2, cy2)], radius=16, fill=card_bg_col)
            hdr_strip_col = (239, 246, 255) if is_light else (22, 42, 72)
            draw.rounded_rectangle([(rx1, cy1), (rx2, cy1 + hdr_band_h)], radius=16, fill=hdr_strip_col)
            draw.rectangle([(rx1, cy1 + hdr_band_h - 16), (rx2, cy1 + hdr_band_h)], fill=hdr_strip_col)
            draw.rectangle([(rx1, cy1 + 12), (rx1 + 16, cy2 - 12)], fill=card_border_col)
            draw.line([(rx1 + 16, cy1 + hdr_band_h), (rx2 - 2, cy1 + hdr_band_h)], fill=(191, 219, 254) if is_light else card_border_col, width=2)
            draw.rounded_rectangle([(rx1, cy1), (rx2, cy2)], radius=16, fill=None, outline=card_border_col, width=3)

            header_str = str(c_item.get("header", f"핵심 기준 {i+1}")).strip()
            metric_str = str(c_item.get("metric", "")).strip()
            header_right_x = rx2 - 24

            if not _is_redundant_metric(header_str, metric_str):
                f_badge_m = load_pil_font(title_font_name, 23, is_bold=True, custom_font_paths=custom_paths)
                m_bb = draw.textbbox((0, 0), metric_str, font=f_badge_m)
                mw = min(230, max(110, (m_bb[2] - m_bb[0]) + 28))
                bx_left = rx2 - mw - 22
                pill_bg = (254, 226, 226) if is_light else (6, 95, 70)
                pill_fg = (185, 28, 28) if is_light else (167, 243, 208)
                pill_bd = (248, 113, 113) if is_light else (16, 185, 129)
                draw.rounded_rectangle([(bx_left, cy1 + 13), (rx2 - 20, cy1 + hdr_band_h - 13)], radius=10, fill=pill_bg, outline=pill_bd, width=2)
                draw_autofit_textbox(
                    draw,
                    metric_str,
                    (bx_left + 10, cy1 + 15, rx2 - 30, cy1 + hdr_band_h - 15),
                    title_font_name,
                    max_font_size=23,
                    min_font_size=14,
                    fill=pill_fg,
                    is_bold=True,
                    custom_font_paths=custom_paths,
                    align="center",
                    valign="center",
                    max_lines=1
                )
                header_right_x = bx_left - 14

            draw_autofit_textbox(
                draw,
                header_str,
                (rx1 + 34, cy1 + 8, max(rx1 + 220, header_right_x), cy1 + hdr_band_h - 8),
                title_font_name,
                max_font_size=uni_hdr_sizes[i],
                min_font_size=18,
                fill=card_border_col if is_light else (52, 211, 153),
                is_bold=True,
                custom_font_paths=custom_paths,
                valign="center"
            )

            draw_autofit_textbox(
                draw,
                c_item.get("body", ""),
                (rx1 + 36, cy1 + hdr_band_h + 12, rx2 - 28, cy2 - 14),
                body_font_name,
                max_font_size=uni_body_sizes[i],
                min_font_size=13,
                fill=text_sub_col,
                is_bold=False,
                custom_font_paths=custom_paths,
                valign="center",
                line_spacing_ratio=0.34
            )

    else:
        cards = slide_data.get("cards", [])
        if not cards:
            raw_lines = [l.strip() for l in slide_data.get("content", "").split("\n") if l.strip()]
            cards = [{"header": f"핵심 포인트 {i+1}", "body": line, "metric": ""} for i, line in enumerate(raw_lines[:4])]

        c_cnt = min(len(cards), 5)
        if c_cnt == 4 and layout == "SELF_AUDIT_2X2":
            mid_y = (174 + content_bottom_y) // 2
            grid_coords = [
                (60, 174, 944, mid_y - 12),
                (976, 174, 1860, mid_y - 12),
                (60, mid_y + 12, 944, content_bottom_y),
                (976, mid_y + 12, 1860, content_bottom_y)
            ]
            hdr_h_2x2 = 70

            hdr_sizes_2x2, body_sizes_2x2 = [], []
            for i in range(4):
                gx1, gy1, gx2, gy2 = grid_coords[i]
                c_item = cards[i]
                hsz, _ = compute_best_font_size(
                    draw,
                    c_item.get("header", ""),
                    (gx1 + 26, gy1 + 10, gx2 - 26, gy1 + hdr_h_2x2 - 10),
                    title_font_name,
                    max_font_size=31,
                    min_font_size=18,
                    is_bold=True,
                    custom_font_paths=custom_paths,
                    max_lines=1
                )
                bsz, _ = compute_best_font_size(
                    draw,
                    c_item.get("body", ""),
                    (gx1 + 30, gy1 + hdr_h_2x2 + 16, gx2 - 28, gy2 - 16),
                    body_font_name,
                    max_font_size=30,
                    min_font_size=14,
                    custom_font_paths=custom_paths,
                    line_spacing_ratio=0.38
                )
                hdr_sizes_2x2.append(hsz)
                body_sizes_2x2.append(bsz)

            uni_hdr_2x2 = unify_sibling_font_sizes(hdr_sizes_2x2, max_spread=2)
            uni_body_2x2 = unify_sibling_font_sizes(body_sizes_2x2, max_spread=2)

            re_ths = []
            for i in range(4):
                gx1, gy1, gx2, gy2 = grid_coords[i]
                _, r_th = compute_best_font_size(
                    draw,
                    cards[i].get("body", ""),
                    (gx1 + 30, gy1 + hdr_h_2x2 + 16, gx2 - 28, gy2 - 16),
                    body_font_name,
                    max_font_size=uni_body_2x2[i],
                    min_font_size=uni_body_2x2[i],
                    custom_font_paths=custom_paths,
                    line_spacing_ratio=0.38
                )
                re_ths.append(r_th)
            avail_2x2_h = (grid_coords[0][3] - 16) - (grid_coords[0][1] + hdr_h_2x2 + 16)
            shared_top_pad = max(16, min(46, (avail_2x2_h - max(re_ths)) // 2))

            for i in range(4):
                gx1, gy1, gx2, gy2 = grid_coords[i]
                c_item = cards[i]
                draw_card_frame_with_header(
                    draw,
                    (gx1, gy1, gx2, gy2),
                    hdr_h_2x2,
                    card_bg_col,
                    card_header_bg,
                    card_border_col,
                    border_w=3,
                    radius=18,
                    is_light=is_light
                )
                draw_autofit_textbox(
                    draw,
                    c_item.get("header", ""),
                    (gx1 + 26, gy1 + 10, gx2 - 26, gy1 + hdr_h_2x2 - 10),
                    title_font_name,
                    max_font_size=uni_hdr_2x2[i],
                    min_font_size=17,
                    fill=(255, 255, 255),
                    is_bold=True,
                    custom_font_paths=custom_paths,
                    valign="center"
                )
                draw_autofit_textbox(
                    draw,
                    c_item.get("body", ""),
                    (gx1 + 30, gy1 + hdr_h_2x2 + shared_top_pad, gx2 - 28, gy2 - 16),
                    body_font_name,
                    max_font_size=uni_body_2x2[i],
                    min_font_size=13,
                    fill=text_sub_col,
                    is_bold=False,
                    custom_font_paths=custom_paths,
                    valign="top",
                    line_spacing_ratio=0.38
                )
        else:
            total_w = 1800
            gap = 28
            card_w = (total_w - gap * (max(1, c_cnt) - 1)) // max(1, c_cnt)
            cy1, cy2 = 174, content_bottom_y
            hdr_h_col = 84

            any_valid_metric = any(
                not _is_redundant_metric(c.get("header", ""), c.get("metric", ""))
                for c in cards[:c_cnt]
            )
            body_start_base = (cy1 + hdr_h_col + 112) if any_valid_metric else (cy1 + hdr_h_col + 24)

            col_hdr_sizes, col_body_sizes = [], []
            target_col_max = 31 if c_cnt <= 2 else (29 if c_cnt == 3 else 26)
            for i, c_item in enumerate(cards[:c_cnt]):
                cx1_p = 60 + i * (card_w + gap)
                cx2_p = 1860 if i == c_cnt - 1 else (cx1_p + card_w)
                hsz, _ = compute_best_font_size(
                    draw,
                    c_item.get("header", f"STEP {i+1}"),
                    (cx1_p + 22, cy1 + 12, cx2_p - 22, cy1 + hdr_h_col - 12),
                    title_font_name,
                    max_font_size=32 if c_cnt <= 2 else 29,
                    min_font_size=17,
                    is_bold=True,
                    custom_font_paths=custom_paths
                )
                bsz, _ = compute_best_font_size(
                    draw,
                    c_item.get("body", ""),
                    (cx1_p + 28, body_start_base, cx2_p - 26, cy2 - 20),
                    body_font_name,
                    max_font_size=target_col_max,
                    min_font_size=13,
                    custom_font_paths=custom_paths,
                    line_spacing_ratio=0.38
                )
                col_hdr_sizes.append(hsz)
                col_body_sizes.append(bsz)

            uni_col_hdr = unify_sibling_font_sizes(col_hdr_sizes, max_spread=2)
            uni_col_body = unify_sibling_font_sizes(col_body_sizes, max_spread=2)

            col_ths = []
            for i, c_item in enumerate(cards[:c_cnt]):
                cx1_p = 60 + i * (card_w + gap)
                cx2_p = 1860 if i == c_cnt - 1 else (cx1_p + card_w)
                _, r_th = compute_best_font_size(
                    draw,
                    c_item.get("body", ""),
                    (cx1_p + 28, body_start_base, cx2_p - 26, cy2 - 20),
                    body_font_name,
                    max_font_size=uni_col_body[i],
                    min_font_size=uni_col_body[i],
                    custom_font_paths=custom_paths,
                    line_spacing_ratio=0.38
                )
                col_ths.append(r_th)
            avail_col_h = (cy2 - 20) - body_start_base
            shared_col_pad = max(12, min(50, (avail_col_h - max(col_ths)) // 3))

            for i, c_item in enumerate(cards[:c_cnt]):
                cx1 = 60 + i * (card_w + gap)
                cx2 = 1860 if i == c_cnt - 1 else (cx1 + card_w)
                draw_card_frame_with_header(
                    draw,
                    (cx1, cy1, cx2, cy2),
                    hdr_h_col,
                    card_bg_col,
                    card_header_bg,
                    card_border_col,
                    border_w=4,
                    radius=18,
                    is_light=is_light
                )

                header_str = str(c_item.get("header", f"STEP {i+1}")).strip()
                metric_str = str(c_item.get("metric", "")).strip()
                draw_autofit_textbox(
                    draw,
                    header_str,
                    (cx1 + 22, cy1 + 12, cx2 - 22, cy1 + hdr_h_col - 12),
                    title_font_name,
                    max_font_size=uni_col_hdr[i],
                    min_font_size=16,
                    fill=(255, 255, 255),
                    is_bold=True,
                    custom_font_paths=custom_paths,
                    align="center" if c_cnt >= 3 else "left",
                    valign="center"
                )

                if any_valid_metric and not _is_redundant_metric(header_str, metric_str):
                    is_toc = (layout == "TOC_STEP")
                    m_bg = ((239, 246, 255) if is_toc else (254, 242, 242)) if is_light else ((12, 54, 62) if is_toc else (58, 22, 34))
                    m_bd = ((59, 130, 246) if is_toc else (248, 113, 113)) if is_light else ((16, 185, 129) if is_toc else (248, 113, 113))
                    m_fg = ((30, 64, 175) if is_toc else (220, 38, 38)) if is_light else ((110, 231, 183) if is_toc else (252, 165, 165))
                    mx1, my1, mx2, my2 = cx1 + 26, cy1 + hdr_h_col + 18, cx2 - 26, cy1 + hdr_h_col + 90
                    draw.rounded_rectangle([(mx1, my1), (mx2, my2)], radius=12, fill=m_bg, outline=m_bd, width=2)
                    draw_autofit_textbox(
                        draw,
                        metric_str,
                        (mx1 + 16, my1 + 8, mx2 - 16, my2 - 8),
                        title_font_name,
                        max_font_size=36 if c_cnt <= 3 else 30,
                        min_font_size=18,
                        fill=m_fg,
                        is_bold=True,
                        custom_font_paths=custom_paths,
                        align="center",
                        valign="center",
                        max_lines=1
                    )

                draw_autofit_textbox(
                    draw,
                    c_item.get("body", ""),
                    (cx1 + 28, body_start_base + shared_col_pad, cx2 - 26, cy2 - 20),
                    body_font_name,
                    max_font_size=uni_col_body[i],
                    min_font_size=13,
                    fill=text_sub_col,
                    is_bold=False,
                    custom_font_paths=custom_paths,
                    valign="top",
                    line_spacing_ratio=0.38
                )

    # 하단 핵심 원칙 / 적용 기준 배너 (외곽 테두리 내부 안착 & x = 60 ~ 1860 전체 폭 정렬)
    bottom_banner = str(slide_data.get("bottom_summary", "")).strip()
    if bottom_banner:
        b_prefix = str(slide_data.get("banner_prefix", "핵심 원칙")).strip()
        full_banner_txt = f"{b_prefix}: {bottom_banner}" if b_prefix else bottom_banner
        draw.rounded_rectangle(
            [(60, 954), (1860, 1028)],
            radius=12,
            fill=(254, 242, 242) if is_light else (6, 78, 59),
            outline=(239, 68, 68) if is_light else (16, 185, 129),
            width=3
        )
        draw_autofit_textbox(
            draw,
            full_banner_txt,
            (86, 960, 1836, 1022),
            body_font_name,
            max_font_size=27,
            min_font_size=14,
            fill=(185, 28, 28) if is_light else (255, 255, 255),
            is_bold=False,
            custom_font_paths=custom_paths,
            valign="center",
            line_spacing_ratio=0.24
        )

    img.save(output_path, quality=95)
    return output_path
# ==========================================
# [10] 고해상도 이미지 기반 파워포인트(.pptx) 생성기 및 고정 슬라이드 빌더
# ==========================================
def generate_highres_image_pptx(slides_data, font_config, theme_mode, leader_photos=None):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total_cnt = len(slides_data)

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, slide_data in enumerate(slides_data):
            slide = prs.slides.add_slide(blank_layout)
            img_path = os.path.join(tmp_dir, f"hd_slide_{idx:03d}.png")
            create_slide_image_hd(slide_data, idx, total_cnt, img_path, font_config, theme_mode, leader_photos=leader_photos)

            slide.shapes.add_picture(
                img_path,
                Inches(0),
                Inches(0),
                width=Inches(13.333),
                height=Inches(7.5)
            )
            notes_slide = slide.notes_slide
            notes_slide.notes_text_frame.text = f"[성우 내레이션 대본]\n{slide_data.get('script', '')}"

    pptx_io = io.BytesIO()
    prs.save(pptx_io)
    pptx_io.seek(0)
    return pptx_io.getvalue()

def build_fixed_event_slide(month_int, rank1, rank2, rank3, prize_amount="10,000원", prize_item="상당의 커피 기프티콘 증정", dialogue_mode=True, year_int=None, edu_label="정기 위생교육"):
    month_str = f"{month_int}월"
    ym_full = f"{year_int}년 {month_str}" if year_int else month_str
    ranks_str = f"{rank1}번째, {rank2}번째, {rank3}번째"
    if dialogue_mode:
        script_text = (
            f"진행자: 자, 오늘 함께 살펴본 {ym_full} {edu_label} 내용은 여기까지입니다! 현장에서 늘 애써주시는 아산공장 임직원 여러분 정말 고생 많으셨습니다.\n"
            f"파트너: 맞습니다! 그리고 여러분이 기다리시는 {month_str} 교육 퀴즈 이벤트 소식도 안내해 주셔야죠!\n"
            f"진행자: 네, 이번 {month_str}에는 퀴즈 만점자분들 중에서 순번 {rank1}번째, {rank2}번째, 그리고 {rank3}번째로 제출해 주신 행운의 주인공 세 분께 {prize_amount} {prize_item} 혜택을 드립니다!\n"
            f"파트너: 오늘 배운 핵심 기준들 가볍게 복습하시면서 지금 바로 퀴즈 참여하시고, 기분 좋은 커피 기프티콘의 주인공이 되어보세요! 오늘도 안전한 하루 보내세요, 감사합니다!"
        )
    else:
        script_text = (
            f"자, 오늘 준비한 {ym_full} {edu_label} 내용은 여기까지입니다! 현장에서 늘 애써주시는 임직원 여러분 정말 고생 많으셨습니다. "
            f"끝으로 기다리시던 {month_str} 교육 이벤트 안내드릴게요! "
            f"이번 {month_str}에는 퀴즈 만점자분들 중 순번 {rank1}번째, {rank2}번째, 그리고 {rank3}번째로 제출해 주신 행운의 주인공 세 분께 "
            f"{prize_amount} {prize_item} 혜택을 드립니다. 지금 바로 퀴즈도 푸시고 시원한 커피 기프티콘의 주인공이 되어보세요! 감사합니다."
        )
    return {
        "layout": "OUTRO_EVENT",
        "type": "OUTRO",
        "title": f"{month_str} 위생교육 이벤트 안내",
        "subtitle": f"마지막으로 {month_str} 교육 이벤트 안내입니다!",
        "event_month": month_str,
        "event_ranks": ranks_str,
        "event_prize_highlight": prize_amount,
        "event_prize_rest": f" {prize_item}",
        "event_closing": "많은 관심과 적극적인 참여 부탁드립니다.",
        "content": (
            f"{month_str}은 만점자 중 순번 {ranks_str} 분에게\n"
            f"{prize_amount} {prize_item}\n"
            f"많은 관심과 적극적인 참여 부탁드립니다."
        ),
        "script": script_text
    }

def build_haccp_cover_and_toc_slides(edu_period_str, main_title, part1_topic, active_team_count, dialogue_mode=True, has_intro_before=False):
    """분기 HACCP·CCP 교육 전용 표지(COVER)와 중복 없는 깔끔한 2파트 목차(TOC_STEP) 슬라이드를 생성합니다."""
    opening_prefix = "" if has_intro_before else f"{MANDATORY_OPENING_LINE} "
    if dialogue_mode:
        cover_script = (
            f"진행자: {opening_prefix}연세유업 아산공장 현장 실무자 및 CCP 모니터링 담당자 여러분, 이번 시간은 {edu_period_str} 정기 HACCP 교육으로 함께합니다.\n"
            f"파트너: 네, 반갑습니다! 오늘 교육은 크게 두 파트로 나누어 진행되는데요, 먼저 '{part1_topic}' 핵심 이론을 살펴본 뒤 각 부서별 CCP 한계기준과 이탈 시 즉각 조치 매뉴얼을 무결점 기준으로 점검해 보겠습니다!"
        )
        toc_script = (
            f"진행자: 오늘 교육 목차를 한눈에 살펴보겠습니다. PART 1에서는 '{part1_topic}'를 주제로 핵심 원리와 현장 관리 포인트를 알아보고요.\n"
            f"파트너: 이어지는 PART 2에서는 아산공장 총 {active_team_count}개 팀·품목의 CCP 모니터링 담당자분들이 반드시 숙지하셔야 할 한계기준과 이상 발생 시 즉각 조치 절차를 팀별로 꼼꼼히 짚어드리겠습니다."
        )
    else:
        cover_script = (
            f"{opening_prefix}연세유업 아산공장 현장 실무자 및 CCP 담당자 여러분, 지금부터 {edu_period_str} 정기 HACCP 교육을 시작하겠습니다. "
            f"이번 교육에서는 '{part1_topic}' 핵심 이론과 부서별 중요관리점 모니터링 무결점 행동 지침을 차례로 살펴보겠습니다."
        )
        toc_script = (
            f"오늘 교육은 두 가지 파트로 진행됩니다. 첫 번째 파트에서는 '{part1_topic}'에 대해 알아보고, "
            f"두 번째 파트에서는 총 {active_team_count}개 팀·품목별 CCP 한계기준과 이탈 시 개선조치 매뉴얼을 상세히 점검하겠습니다."
        )

    cover_slide = {
        "layout": "COVER",
        "type": "COVER",
        "title": main_title,
        "subtitle": f"{edu_period_str} 현장 실무자 및 CCP 담당자 정기 교육",
        "content": "",
        "cards": [],
        "table_headers": [],
        "table_rows": [],
        "bottom_summary": "",
        "visual_prompt": "Isometric 3D technical illustration of a modern dairy factory smart HACCP control system with pasteurization tank, inline filter, metal detector, and digital critical control point dashboard, centered full view, strictly no text or letters",
        "script": cover_script
    }

    toc_slide = {
        "layout": "TOC_STEP",
        "type": "TOC",
        "title": "교육 목차 (HACCP & CCP Curriculum)",
        "subtitle": "",
        "content": "",
        "cards": [
            {
                "header": "PART 01. HACCP 핵심 이론 및 기준",
                "sub": "",
                "metric": "핵심 이론 및 원칙",
                "body": f"- 이번 분기 핵심 테마: {part1_topic}\n- 식품안전관리인증기준(HACCP)의 사전 예방 원리 및 현장 관리 포인트 이해"
            },
            {
                "header": "PART 02. CCP 모니터링 담당자 교육",
                "sub": "",
                "metric": f"총 {active_team_count}개 팀·품목 매뉴얼",
                "body": "- 부서·품목별 중요관리점(CCP) 위해요소 및 한계기준(CL) 정확 숙지\n- 정시 모니터링 주기·방법 및 한계기준 이탈 시 즉각 개선조치 절차"
            }
        ],
        "table_headers": [],
        "table_rows": [],
        "bottom_summary": "사전 예방적 HACCP 원리 이해부터 현장 CCP 무결점 모니터링·개선조치까지 완벽히 숙지합니다.",
        "visual_prompt": "",
        "script": toc_script
    }
    return [cover_slide, toc_slide]

def build_haccp_closing_slide(edu_period_str, active_team_count, dialogue_mode=True):
    """분기 HACCP 교육을 깔끔하게 마무리하는 4대 무결점 행동 수칙 요약 슬라이드입니다."""
    if dialogue_mode:
        sc = (
            f"진행자: 자, 이렇게 해서 {edu_period_str} 정기 HACCP 이론부터 총 {active_team_count}개 팀·품목의 CCP 모니터링 및 개선조치 매뉴얼까지 모두 확인해 보았습니다.\n"
            f"파트너: 현장에서 한계기준 이탈이 발생했을 때 가장 중요한 건 임의로 판단해 넘기지 않고 즉시 작업을 중지하거나 정해진 절차대로 재살균·분리보관·보고를 실행하는 거잖아요!\n"
            f"진행자: 맞습니다. 오늘 짚어드린 각 공정의 온도, 시간, 여과망 메쉬, 금속검출 감도 기준을 다시 한번 현장에서 점검해 주시고, 무결점 식품 안전을 함께 지켜주시기 바랍니다. 임직원 여러분 고생 많으셨습니다, 감사합니다!"
        )
    else:
        sc = (
            f"이상으로 {edu_period_str} 정기 HACCP 교육과 총 {active_team_count}개 팀·품목별 CCP 모니터링 행동 지침 교육을 모두 마치겠습니다. "
            f"현장 담당자 여러분께서는 정해진 모니터링 주기를 철저히 준수하시고, 한계기준 이탈 발생 시 매뉴얼에 따른 즉각 보고와 개선조치를 무결점으로 실행해 주시기 바랍니다. 고생 많으셨습니다, 감사합니다."
        )
    return {
        "layout": "SELF_AUDIT_2X2",
        "type": "OUTRO",
        "title": "CCP 모니터링 담당자 4대 무결점 행동 수칙",
        "subtitle": "",
        "content": "",
        "cards": [
            {
                "header": "1. 한계기준(CL) 정확 숙지",
                "sub": "",
                "metric": "",
                "body": "[V] 본인 담당 공정의 살균·멸균 온도, 유량(시간), 여과망 규격(Mesh), 금속검출 감도 기준을 오차 없이 숙지했는가?"
            },
            {
                "header": "2. 정시 모니터링 및 실측 기록",
                "sub": "",
                "metric": "",
                "body": "[V] 작업 전·중·후 정해진 모니터링 주기를 엄수하고, 확인 즉시 실제 측정값을 정확하게 기록하고 있는가?"
            },
            {
                "header": "3. 이탈 시 즉시 정지·격리·개선조치",
                "sub": "",
                "metric": "",
                "body": "[V] 한계기준 이탈 발견 즉시 생산 중단·밸브 전환·이전 모니터링 시점 이후 생산분 격리 및 재검사를 실행하는가?"
            },
            {
                "header": "4. 즉시 보고 및 재발 방지 검증",
                "sub": "",
                "metric": "",
                "body": "[V] 이상 발생 시 소속 팀장 및 품질안전부문에 즉시 보고하고 원인 제거·설비 정비 후 재가동 절차를 준수하는가?"
            }
        ],
        "table_headers": [],
        "table_rows": [],
        "bottom_summary": "기록하지 않은 것은 관리하지 않은 것이며, 한계기준 이탈 시 즉각 조치가 연세유업 고객 신뢰의 핵심입니다.",
        "visual_prompt": "",
        "script": sc
    }

def media_worker(idx, slide_data, total_slides, temp_dir, font_config, theme_mode, tts_config, leader_photos):
    img_path = os.path.join(temp_dir, f"slide_{idx:03d}.png")
    audio_path = os.path.join(temp_dir, f"audio_{idx:03d}.mp3")
    create_slide_image_hd(slide_data, idx, total_slides, img_path, font_config, theme_mode, leader_photos=leader_photos)
    create_natural_tts_audio(slide_data.get("script", ""), audio_path, tts_config)
    return idx, img_path, audio_path

# ==========================================
# [11] Gemini 3.8 Flash 기획 · PART 1 격리형 웹 검색 · 10~15분 대본 확장 엔진
# ==========================================
def generate_ai_storyboard(topic, edu_year_num, edu_month_str, body_slide_count, intro_config, uploaded_gemini_files, extra_source_text, dialogue_mode=True):
    """[월간 정기 위생교육 전용] 웹 검색(tools)이 물리적으로 차단된 상태에서 첨부 자료 기반으로 기획합니다."""
    client = get_genai_client(GEMINI_API_KEY)
    generation_config = types.GenerateContentConfig(temperature=0.25, max_output_tokens=65536)
    edu_ym_full = f"{edu_year_num}년 {edu_month_str}"

    if intro_config["mode"] != "당부 말씀 슬라이드 생략":
        intro_instruction = f"""
        [슬라이드 1 (고정 오프닝: '월간 위생교육 전 당부말씀' - 상단 생산본부장 1단 와이드 + 하단 3개 부문장 3열 구조)]:
- 반드시 첫 번째 슬라이드는 "layout": "INTRO_1TOP_3BOT", "title": "월간 위생교육 전 당부말씀" 으로 설정하십시오.
- "cards" 배열에 정확히 아래 순서대로 4명의 리더 당부 말씀을 넣으십시오 (입력된 원문을 단 한 글자도 요약·생략하지 말고 그대로 유지):
          1) {{"header": "생산본부", "sub": "생산본부장", "body": "..."}}
          2) {{"header": "유제품생산부문", "sub": "유제품생산부문장", "body": "..."}}
          3) {{"header": "상온제품생산부문", "sub": "상온제품생산부문장", "body": "..."}}
          4) {{"header": "품질안전부문", "sub": "품질안전부문장", "body": "..."}}
- [입력된 당부 말씀 원문]:\n{intro_config.get("custom_text", "")}
        """
    else:
        intro_instruction = "[인트로 생략]: INTRO_1TOP_3BOT 없이 표지(COVER)부터 시작하십시오."

    if dialogue_mode:
        script_style_rule = f"""
        [성우 대본("script") 작성 절대 원칙 - NotebookLM 2인 티키타카 대화형 (남성 메인 진행자 고정)]:
- 화자 역할 고정: `진행자:`는 교육을 주관하는 **'식품안전팀 곽정혁' 본인(남성 메인 진행자)**이고, `파트너:`는 함께 호흡을 맞추며 질문·공감하는 보조 진행자입니다!
- **[첫 슬라이드 도입부 필수 고정 멘트]**: 가장 첫 번째 슬라이드(인덱스 0번)의 첫 발화는 반드시 `진행자: {MANDATORY_OPENING_LINE}` 로 시작해야 합니다! 이어지는 표지(COVER) 슬라이드에서는 이번 `{edu_ym_full}` 교육 핵심 주제('{topic}')를 명확히 소개하십시오.
- 반드시 `진행자:`와 `파트너:` 두 명의 화자가 실제 스튜디오에서 마주 앉아 자연스럽게 묻고 답하며 맞장구치는 대화 형식으로 작성하십시오!
- 각 발화 줄 맨 앞에 정확히 `진행자: ` 또는 `파트너: `를 붙이고 줄바꿈(`\\n`)으로 구분하십시오 (`진행자(곽정혁):`처럼 괄호를 넣지 마십시오).
- 기계적인 낭독투 대신 "어? 그런데 현장에서 이 부분은 왜 특히 조심해야 할까요?", "아, 그거 정말 중요한 포인트예요! 왜냐하면요," 같은 실제 사람의 호흡과 추임새를 살리되, 법적 수치와 팩트는 100% 정확히 전달하십시오.
        """
    else:
        script_style_rule = f"""
        [성우 대본("script") 작성 절대 원칙 - 1인 남성 전문 강사 구어체]:
- 화자는 교육을 주관하는 **'식품안전팀 곽정혁' 본인(남성 강사)**입니다.
- **[첫 슬라이드 도입부 필수 고정 멘트]**: 가장 첫 번째 슬라이드(인덱스 0번)의 첫 문장은 반드시 `"{MANDATORY_OPENING_LINE}"` 로 시작해야 합니다! 이어지는 표지(COVER) 슬라이드에서는 이번 `{edu_ym_full}` 교육 핵심 주제('{topic}')를 명확히 소개하십시오.
- 문어체("~함", "~바랍니다")를 피하고, 실제 인기 강사가 현장 작업자와 눈을 맞추며 대화하듯 생동감 있는 구어체("~거든요", "자, 여기서 꼭 기억할 포인트가 있습니다!")와 호흡용 쉼표(,)를 꼼꼼히 넣어 작성하십시오.
        """

    system_prompt = f"""
    당신은 연세유업 아산공장 식품안전팀(담당자: 곽정혁)의 수석 위생교육 콘텐츠 디렉터이자 HACCP 전문가입니다.
    참고 동영상이나 문서가 주어지면 그 안의 **핵심 교육 내용·법적 기준·수치·원칙만 정확히 추출**하여 재구성하십시오.
    원문에 없는 허위 수치나 규정을 임의로 추정·창작하지 마십시오.
    (※ 마지막 이벤트 안내 슬라이드는 파이썬 코드가 자동 결합하므로 생성하지 마십시오.)

    [교육 기준 연월]: {edu_ym_full} (※ 절대 주의: 참고 문서나 영상에 2023년, 2024년, 2025년 등 과거 연도가 적혀 있더라도 이번 교육의 기준 연도는 반드시 `{edu_year_num}년`입니다! 표지의 `subtitle`이나 대본에 교육 시기를 적을 때 반드시 `{edu_ym_full}`로 표기하십시오.)
    [교육 핵심 주제]: {topic}
    [생성 장수]: 표지(COVER, 1장) + 목차(TOC_STEP, 1장) + 본론 상세({body_slide_count}장)

    {intro_instruction}

    [시각화 및 레이아웃("layout") 배정 핵심 규칙]:
1. "COVER": 표지 슬라이드의 `subtitle`에는 `{edu_ym_full} 연세유업 아산공장 정기 위생교육` 형태로 정확한 연도({edu_year_num}년)를 기입하고, 우측에 들어갈 대표 3D 위생 도면 영문 프롬프트("visual_prompt")를 반드시 작성하십시오.
2. "TOC_STEP": 3~4단계 전체 교육 목차 카드. (※ 각 목차 카드의 `header`는 `"STEP 01. 영역 제목"` 형태로 간결하게 적고, `metric` 필드는 `header`와 중복되지 않는 핵심 요약 키워드 1개를 적거나 비워두십시오. 절대 `header`와 똑같은 단어를 `metric`에 중복 기입하지 마십시오!)
3. 본론 슬라이드({body_slide_count}장) 중 **최소 70% 이상을 반드시 "SPLIT_VISUAL" 레이아웃으로 배정**하십시오!
  - 각 카드 소제목("header")은 한 줄에 깔끔하게 들어오도록 **18자 이내**로 명확히 작성하고, 강조 뱃지("metric")는 **10자 이내의 핵심 수치 또는 핵심 키워드**만 기입하십시오 (`header`와 중복 단어 금지).
  - 카드 본문("body")과 하단 요약("bottom_summary")은 도중에 끊기지 않도록 **끝맺음이 명확하고 완결된 문장(또는 완결된 개조식 구문 2~3줄)**으로 균형 있게 작성하며, 줄머리 기호는 폰트 깨짐이 없는 하이픈(`- `)만 사용하십시오 (`•`, `□` 사용 금지).
  - "visual_prompt": 해당 슬라이드의 우측 카드("cards")에 적힌 설비·행동·위생 수칙이 하나의 3D 아이소메트릭 도면 안에 직관적으로 묘사되도록 구체적인 영문 프롬프트를 작성하고, `"strictly no text or letters"`를 포함하십시오.
  - "CARDS_3COL": 핵심 수치 비교가 필요한 1~2장에 사용 ("metric" 필드에 짧은 강조 수치 기입).
  - "TABLE_MATRIX": 기준표나 구역 비교 등 표가 필요한 1~2장에 사용 ("table_headers", "table_rows" 필수 작성).
  - "SELF_AUDIT_2X2": 본론 가장 마지막 장은 현장 작업자용 '핵심 자가 진단 체크리스트' 4분할 카드로 구성하십시오 (각 줄 앞에 `[V] ` 표기).

    {script_style_rule}

    [출력 형식 규칙]:
    먼저 <pre_calc> 태그 안에 슬라이드별 카드 구성과 맞춤형 도면 구상을 요약하고, 이어서 <json_output> 태그 안에 순수 JSON 배열만 출력하십시오. (코드 축약 및 '...' 생략 절대 금지)

    <pre_calc>
    사전 설계 요약
    </pre_calc>
    <json_output>
    [
      {{
        "layout": "SPLIT_VISUAL",
        "type": "BODY",
        "title": "설비 배치 및 예방보전 유지관리",
        "subtitle": "",
        "content": "",
        "cards": [
          {{"header": "위생적 배치 및 오염 방지", "sub": "", "metric": "벽·바닥 이격", "body": "- 세척·소독이 용이하도록 설비와 벽면, 바닥 사이에 충분한 작업 공간 및 이격 거리 확보\\n- 개방형 이송 라인 상부에는 이물 낙하 방지용 투명 아크릴 커버 설치"}},
          {{"header": "예방보전 및 유휴설비 관리", "sub": "", "metric": "보호커버 랩핑", "body": "- 정기 점검표 기반 마모 부품, 가스켓, 볼트·너트 조임 상태 주기적 점검\\n- 장기 미사용 유휴설비는 세척·소독 후 보호 랩핑 처리 및 식별표 부착"}}
        ],
        "table_headers": [],
        "table_rows": [],
        "bottom_summary": "설비는 세척하기 편하게 띄워 배치하고, 쉬고 있는 설비는 랩핑 후 이름표를 붙여줍니다.",
        "visual_prompt": "Isometric 3D technical illustration of a hygienic dairy factory floor: stainless steel machine positioned with clear gap from walls and floor, transparent acrylic shield over conveyor line, and a clean plastic-wrapped idle machine, centered full view, strictly no text or letters",
        "script": "진행자: 자, 이번에는 현장의 제조 설비를 어떻게 배치하고 관리해야 하는지 살펴볼까요?\\n파트너: 네! 현장에 가보면 설비가 벽에 딱 붙어 있지 않고 일정 간격 떨어져 있잖아요. 이게 다 청소와 소독을 구석구석 완벽하게 하기 위한 거군요!"
      }}
    ]
    </json_output>
    """

    payload = []
    if uploaded_gemini_files:
        payload.extend(uploaded_gemini_files)
    if extra_source_text.strip():
        payload.append(f"[참고 원문 데이터]:\n{extra_source_text}")
    payload.append(system_prompt)

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=PLANNING_MODEL,
                contents=payload,
                config=generation_config
            )
            raw_text = response.text
            pre_match = re.search(r'<pre_calc>(.*?)</pre_calc>', raw_text, re.DOTALL)
            pre_log = pre_match.group(1).strip() if pre_match else ""

            json_match = re.search(r'<json_output>(.*?)</json_output>', raw_text, re.DOTALL)
            json_str = json_match.group(1).strip() if json_match else raw_text
            json_str = re.sub(r'^```json\s*', '', json_str)
            json_str = re.sub(r'^```\s*', '', json_str)
            json_str = re.sub(r'\s*```$', '', json_str).strip()

            slides_data = json.loads(json_str)
            return slides_data, pre_log, None
        except Exception as e:
            if attempt < 2:
                time.sleep(4)
                continue
            return None, None, f"AI 기획안 생성 오류 ({PLANNING_MODEL}): {e}"

def generate_haccp_part1_slides(
    part1_topic,
    edu_period_str,
    part1_slide_count,
    uploaded_gemini_files,
    extra_source_text,
    dialogue_mode=True,
    use_web_search=False
):
    """
    [분기 HACCP 교육 — PART 1 이론 파트 전용 생성기]
    - 오직 이 함수에서 `use_web_search=True`일 때만 오늘 날짜 기준 GoogleSearch 도구가 활성화됩니다.
    - PART 2(팀별 CCP 마스터 표)와는 완전히 격리되어 있으므로 사내 CCP 기준에는 어떠한 영향도 주지 않습니다.
    """
    client = get_genai_client(GEMINI_API_KEY)
    today_iso = datetime.date.today().strftime("%Y-%m-%d")

    if use_web_search:
        gen_cfg = types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=65536,
            tools=[types.Tool(google_search=types.GoogleSearch())]
        )
        source_policy = (
            f"[실시간 웹 검색 그라운딩 활성화 (기준일: {today_iso})]:\n"
            f"- 오늘 날짜({today_iso}) 기준으로 대한민국 식품의약품안전처(MFDS) 및 한국식품안전관리인증원(KAHACCP)의 공식 고시·가이드라인을 검색하여 '{part1_topic}'에 대한 정확한 팩트만 정리하십시오.\n"
            f"- 확인되지 않은 사내 고유 설비 번호나 임의의 한계기준 수치는 절대 추정·창작하지 마십시오."
        )
    else:
        gen_cfg = types.GenerateContentConfig(temperature=0.2, max_output_tokens=65536)
        source_policy = (
            "[오프라인 표준 지식 / 첨부 문서 기반 모드]:\n"
            "- 첨부된 참고 자료나 텍스트가 있으면 그 내용을 최우선으로 반영하고, 첨부 자료가 없으면 검증된 식품 및 축산물 안전관리인증기준(HACCP) 표준 이론과 원칙만 정확히 기술하십시오.\n"
            "- 확인되지 않은 수치나 사내 고유 설비명은 절대 추정·창작하지 마십시오."
        )

    spk_rule = (
        "반드시 남성 메인 진행자(`진행자:` = 식품안전팀 곽정혁)와 보조 진행자(`파트너:`) 두 명이 자연스럽게 묻고 답하는 대화 형식(`진행자: ...\\n파트너: ...`)으로 작성하십시오."
        if dialogue_mode else
        "연세유업 아산공장 식품안전팀 곽정혁 강사가 현장 실무자에게 알기 쉽게 설명하는 1인 구어체로 작성하십시오."
    )

    prompt = f"""
    당신은 연세유업 아산공장 식품안전팀의 HACCP 전문 강사입니다.
    이번 `{edu_period_str} 정기 HACCP 교육`의 **PART 1 이론 파트** 본론 슬라이드 정확히 **{part1_slide_count}장**을 설계하십시오.
    (※ 표지, 목차, 그리고 PART 2 부서별 CCP 모니터링 표는 별도 파이썬 엔진이 자동 결합하므로 절대 생성하지 마십시오! 오직 PART 1 이론 본론 슬라이드 {part1_slide_count}장만 생성하십시오.)

    [PART 1 핵심 주제]: {part1_topic}
    {source_policy}

    [레이아웃 및 시각 통일성 규칙]:
    - {part1_slide_count}장 중 최소 절반 이상은 `"SPLIT_VISUAL"` 레이아웃(좌측 3D 도면 `visual_prompt` 영문 작성 + 우측 핵심 카드 2~3개)으로 배정하고, 내용 성격에 따라 `"CARDS_3COL"`, `"TABLE_MATRIX"`, `"SELF_AUDIT_2X2"`를 조화롭게 사용하십시오.
    - 각 카드 소제목(`header`)은 **18자 이내**로 간결하게 작성하고, 강조 뱃지(`metric`)는 `header`와 중복되지 않는 **10자 이내의 핵심 키워드**만 적으십시오.
    - 같은 슬라이드 내 카드들의 본문(`body`) 분량을 서로 비슷하게(카드당 완결된 개조식 2~3줄) 맞추고, 줄머리는 하이픈(`- `)만 사용하십시오.
    - `visual_prompt`에는 반드시 `"strictly no text or letters"`를 포함하십시오.
    - [성우 대본 규칙]: {spk_rule}

    먼저 <pre_calc> 태그에 구성을 요약하고 <json_output> 태그 안에 순수 JSON 배열(정확히 {part1_slide_count}개 객체)만 출력하십시오. (축약 절대 금지)
    <pre_calc>
    PART 1 설계 요약
    </pre_calc>
    <json_output>
    [
      {{
        "layout": "SPLIT_VISUAL",
        "type": "BODY",
        "title": "슬라이드 제목",
        "subtitle": "",
        "content": "",
        "cards": [
          {{"header": "핵심 항목 1", "sub": "", "metric": "강조 키워드", "body": "- 핵심 설명 1\\n- 핵심 설명 2"}}
        ],
        "table_headers": [],
        "table_rows": [],
        "bottom_summary": "한 줄 핵심 원칙 요약",
        "visual_prompt": "Isometric 3D technical illustration of ..., strictly no text or letters",
        "script": "진행자: ...\\n파트너: ..."
      }}
    ]
    </json_output>
    """

    payload = []
    if uploaded_gemini_files:
        payload.extend(uploaded_gemini_files)
    if extra_source_text.strip():
        payload.append(f"[최우선 반영 참고 원문]:\n{extra_source_text}")
    payload.append(prompt)

    for attempt in range(3):
        try:
            current_cfg = gen_cfg
            if attempt == 2 and use_web_search:
                current_cfg = types.GenerateContentConfig(temperature=0.2, max_output_tokens=65536)
            resp = client.models.generate_content(
                model=PLANNING_MODEL,
                contents=payload,
                config=current_cfg
            )
            raw_text = resp.text
            pre_match = re.search(r'<pre_calc>(.*?)</pre_calc>', raw_text, re.DOTALL)
            pre_log = pre_match.group(1).strip() if pre_match else ""

            json_match = re.search(r'<json_output>(.*?)</json_output>', raw_text, re.DOTALL)
            json_str = json_match.group(1).strip() if json_match else raw_text
            json_str = re.sub(r'^```json\s*', '', json_str)
            json_str = re.sub(r'^```\s*', '', json_str)
            json_str = re.sub(r'\s*```$', '', json_str).strip()

            slides_data = json.loads(json_str)
            return slides_data, pre_log, None
        except Exception as e:
            if attempt < 2:
                time.sleep(3)
                continue
            return None, None, f"HACCP PART 1 생성 오류: {e}"

def generate_scripts_for_existing_pdf(pdf_pages_info, edu_year_num, edu_month_str, topic, dialogue_mode=True, has_intro_before=False, edu_type_label="정기 위생교육"):
    client = get_genai_client(GEMINI_API_KEY)
    edu_ym_full = f"{edu_year_num}년 {edu_month_str}"
    slides_text_dump = "\n\n".join([f"[슬라이드 {p['page_num']} 텍스트]:\n{p['text']}" for p in pdf_pages_info])
    first_page_rule = (
        ""
        if has_intro_before else
        f"단, 슬라이드 1번의 가장 첫 문장은 반드시 '{'진행자: ' if dialogue_mode else ''}{MANDATORY_OPENING_LINE}' 로 시작하십시오."
    )
    spk_rule = (
        f"반드시 남성 메인 진행자(`진행자:` = 식품안전팀 곽정혁)와 보조 진행자(`파트너:`) 두 명이 자연스럽게 질문하고 맞장구치며 설명하는 NotebookLM 2인 팟캐스트 대화 형식으로 작성하십시오. {first_page_rule}"
        if dialogue_mode else
        f"실제 남성 전문 강사(식품안전팀 곽정혁)가 현장 작업자들과 눈을 맞추며 친근하게 설명하는 1인 구어체 내레이션으로 작성하십시오. {first_page_rule}"
    )
    prompt = f"""
    다음은 연세유업 아산공장 '{edu_ym_full} {edu_type_label} ({topic})' 슬라이드 총 {len(pdf_pages_info)}장의 텍스트입니다.
    슬라이드 1번부터 {len(pdf_pages_info)}번까지 단 한 장도 빠짐없이 대본(script)을 작성하십시오.
    (※ 교육 기준 시기는 `{edu_ym_full}`이므로 과거 연도로 잘못 말하지 않도록 주의하십시오.)
    {spk_rule}
    원문에 있는 수치는 100% 정확하게 전달하고 없는 사실을 추측하지 마십시오.

    반드시 아래 순수 JSON 배열 포맷으로만 출력하십시오 (개수: 정확히 {len(pdf_pages_info)}개):
    [
      {{"page_num": 1, "title": "슬라이드 1 요약 제목", "script": "1번 슬라이드 생동감 있는 대본"}},
      ...
    ]

    [추출된 슬라이드 텍스트 전체]:
    {slides_text_dump}
    """
    resp = client.models.generate_content(model=PLANNING_MODEL, contents=prompt)
    clean_j = re.sub(r'^```json\s*|\s*```$', '', resp.text.strip(), flags=re.MULTILINE).strip()
    return json.loads(clean_j)

def expand_scripts_for_target_duration(
    slides_data,
    topic,
    edu_year_num,
    edu_month_str,
    target_minutes,
    voice_speed=1.00,
    extra_source_text="",
    dialogue_mode=True,
    edu_type_label="정기 위생교육"
):
    """
    말하기 속도를 늦추지 않고 목표 시간(10~15분)을 채우기 위해 4장 단위 병렬 배치로 대본을 심층 확장합니다.
    ※ 이 함수에는 웹 검색(tools)이 절대 연결되지 않으므로 외부 데이터 환각이 발생하지 않으며,
       특히 'CCP_MATRIX' 슬라이드는 표에 적힌 한계기준·주기·설비명·개선조치 수치를 100% 오차 없이 전달합니다.
    """
    if not slides_data or target_minutes <= 4:
        return slides_data

    edu_ym_full = f"{edu_year_num}년 {edu_month_str}"
    chars_per_min = int(420 * float(voice_speed))
    total_target_chars = int(target_minutes * chars_per_min)
    current_total_chars = sum(len(re.sub(r'(진행자|파트너)\s*:\s*', '', str(s.get("script", ""))).strip()) for s in slides_data)

    if current_total_chars >= int(total_target_chars * 0.92):
        return slides_data

    weights = []
    for s in slides_data:
        lay = s.get("layout", "BODY")
        if lay == "CCP_MATRIX":
            row_cnt_bonus = 0.15 * max(0, len(s.get("table_rows", [])) - 1)
            weights.append(1.30 + row_cnt_bonus)
        elif lay in ("INTRO_1TOP_3BOT", "INTRO_4GRID"):
            weights.append(1.35)
        elif lay in ("COVER", "TOC_STEP", "OUTRO_EVENT", "PART_DIVIDER"):
            weights.append(0.70)
        else:
            weights.append(1.08)
    weight_sum = sum(weights) if sum(weights) > 0 else len(slides_data)

    slide_targets = [max(220, int(total_target_chars * (w / weight_sum))) for w in weights]
    source_excerpt = extra_source_text[:6000] if extra_source_text else ""

    mode_guide = (
        f"반드시 `진행자: ...\\n파트너: ...` 형태의 2인 대담 형식을 유지하십시오! (`진행자:`는 남성 메인 강사인 식품안전팀 곽정혁 본인, `파트너:`는 보조 진행자입니다. 괄호 없이 `진행자:`와 `파트너:`만 표기) 특히 `slide_idx: 0`번(첫 번째 슬라이드)의 첫 문장은 반드시 `진행자: {MANDATORY_OPENING_LINE}` 로 시작해야 합니다! 한 슬라이드 안에서 진행자와 파트너가 4~6번 이상 자연스럽게 질문·공감·실무 설명을 주고받으며 진짜 사람끼리 대화하는 느낌을 살리십시오."
        if dialogue_mode else
        f"1인 남성 전문 강사(식품안전팀 곽정혁)가 현장에서 친근하게 풀어서 이야기하는 구어체 형식을 유지하되, `slide_idx: 0`번(첫 번째 슬라이드)의 첫 문장은 반드시 `{MANDATORY_OPENING_LINE}` 로 시작하십시오."
    )

    def _expand_batch(batch_items):
        client = get_genai_client(GEMINI_API_KEY)
        batch_desc = []
        for s_idx, s_obj, min_ch in batch_items:
            cards_txt = json.dumps(s_obj.get("cards", []), ensure_ascii=False)
            tbl_txt = json.dumps(
                {"headers": s_obj.get("table_headers", []), "rows": s_obj.get("table_rows", [])},
                ensure_ascii=False
            )
            batch_desc.append(
                f"--- [슬라이드 인덱스: {s_idx}] ---\n"
                f"- 레이아웃: {s_obj.get('layout', '')}\n"
                f"- 제목: {s_obj.get('title', '')}\n"
                f"- 본문/하단주석: {s_obj.get('content', '')} / {s_obj.get('bottom_summary', '')}\n"
                f"- 카드 데이터: {cards_txt}\n"
                f"- 표 데이터: {tbl_txt}\n"
                f"- 기존 대본 초안: {s_obj.get('script', '')}\n"
                f"- [필수 목표 순수 대사 글자 수]: 공백 포함 최소 {min_ch}자 ~ {min_ch + 120}자 이상 작성"
            )

        joined_batch = "\n\n".join(batch_desc)
        prompt = f"""
        당신은 연세유업 아산공장 식품안전팀의 교육 방송 작가입니다.
        이번 '{edu_ym_full} {edu_type_label} ({topic})' 영상이 법정 교육 시간 기준인 총 {target_minutes}분 분량을 정상 말속도로 자연스럽게 채울 수 있도록, 아래 슬라이드들의 대본("script")을 심층 확장하십시오.

        [절대 준수 규칙]:
1. 팩트 및 수치 100% 엄수 (추정·창작 절대 금지):
   - 슬라이드 카드·표·기존 대본 및 참고 원문에 명시된 기준과 수치만 사용하십시오. 원문에 없는 과태료, 법조항 번호, 임의 온도를 절대 지어내지 마십시오.
   - 특히 레이아웃이 `'CCP_MATRIX'`인 슬라이드는 표(`table_rows`)에 적힌 **모든 CCP 번호(CCP-1B, CCP-2P 등), 공정명, 위해요소, 한계기준 수치(온도·시간·유량·메쉬·Fe/SUS mm·농도·전류값·분사량), 설비 코드(HWS-3007, P-4004 등), 모니터링 주기, 그리고 이탈 시 개선조치 단계(①, ②, ③...)**를 단 하나도 빠뜨리거나 숫자를 바꾸지 말고 현장 담당자가 귀로 듣고 완벽히 숙지할 수 있도록 친절하고 명확하게 풀어서 설명하십시오.
   - 이번 교육 기준 시기는 `{edu_ym_full}`이므로 2024년·2025년 등 과거 연도로 잘못 언급하지 마십시오.
2. 고정 슬라이드 보존:
   - `slide_idx: 0`이 포함되어 있다면 대본 맨 첫 문장을 반드시 '{'진행자: ' if dialogue_mode else ''}{MANDATORY_OPENING_LINE}' 로 시작하십시오.
   - 'INTRO_1TOP_3BOT'(당부말씀)는 생산본부장, 유제품생산부문장, 상온제품생산부문장, 품질안전부문장 4분의 핵심 당부 말씀을 모두 빠짐없이 소개하십시오.
   - 'OUTRO_EVENT'(이벤트 안내)는 기존 대본의 당첨 순번 숫자와 경품 금액 문구를 100% 동일하게 유지하십시오.
3. 화법 및 구성: {mode_guide}
   단순 문장 반복 없이 왜 이 기준이 중요한지, 작업 현장에서 어떻게 확인하고 이탈 시 누구에게 보고하며 어떻게 조치해야 하는지를 매끄럽게 풀어서 각 슬라이드의 [필수 목표 순수 대사 글자 수]를 반드시 달성하십시오.

        [참고 원문 발췌]:
        {source_excerpt}

        [확장 대상 슬라이드 목록]:
        {joined_batch}

        반드시 아래 순수 JSON 배열 형식으로만 출력하십시오 (축약 절대 금지):
        [
          {{"slide_idx": 0, "script": "목표 글자 수를 완벽히 충족하는 생동감 넘치는 대본 전체"}},
          ...
        ]
        """
        cfg = types.GenerateContentConfig(temperature=0.2, max_output_tokens=65536)
        for attempt in range(2):
            try:
                resp = client.models.generate_content(model=PLANNING_MODEL, contents=prompt, config=cfg)
                raw = re.sub(r'^```json\s*|\s*```$', '', resp.text.strip(), flags=re.MULTILINE).strip()
                return json.loads(raw)
            except Exception:
                time.sleep(2)
        return []

    batches = []
    batch_size = 4
    for i in range(0, len(slides_data), batch_size):
        chunk = [
            (idx, slides_data[idx], slide_targets[idx])
            for idx in range(i, min(i + batch_size, len(slides_data)))
        ]
        batches.append(chunk)

    with ThreadPoolExecutor(max_workers=3) as ex:
        futures = [ex.submit(_expand_batch, b) for b in batches]
        for fut in as_completed(futures):
            res_list = fut.result()
            if isinstance(res_list, list):
                for item in res_list:
                    s_i = item.get("slide_idx")
                    new_sc = str(item.get("script", "")).strip()
                    if isinstance(s_i, int) and 0 <= s_i < len(slides_data):
                        old_sc = str(slides_data[s_i].get("script", "")).strip()
                        if len(new_sc) > len(old_sc):
                            slides_data[s_i]["script"] = new_sc

    return slides_data

# ==========================================
# [11-B] 정기 평가 문제(5문항) & 분기별 4종 로테이션 + 20문항 문제은행 하이브리드 엔진
# ==========================================
QUIZ_STYLE_ANCHOR_EXAMPLES = """
[연세유업 10월·11월 실제 기출 표본 — 문체·선지 길이·난이도·해설 톤 절대 기준]:
- 1번 표본 (정의형 O/X, 정답 무조건 (1) O):
  질문: 다음 내용 중 '시설·설비, 용수 및 보관·운송 관리'에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오.
  정의지문: 시설·설비, 용수 및 보관·운송 관리는 HACCP 선행요건 프로그램의 핵심 축으로, 설비 결함이나 수질 오염, 보관·운송 중 온도 이탈을 사전에 차단하여 최종 제품의 안전성을 확보하는 필수 관리 기준이다.
  정답: (1) O
  해설: 시설·설비, 용수, 보관·운송 관리는 HACCP 선행요건 프로그램의 핵심 축이자 제품 안전성을 보증하는 필수 관리 기준입니다. 설명에 틀린 부분이 없으므로 정답은 O입니다.

- 기본 통과형 4지선다 표본 (필수·금지 수칙을 상황적 핑계로 예외 허용/생략 무방이라 왜곡):
  질문: 제조시설 및 설비의 위생 관리에 대한 설명으로 틀린 것은?
  (1) 식품과 직접 접촉하는 표면은 스테인리스스틸(STS) 등 공인된 식품용 적합 재질을 의무적으로 사용해야 한다.
  (2) 나무 재질이나 일반 목공용 장갑, 비식품용 붉은 고무통은 미생물 번식 및 이물 우려로 현장에서 엄격히 금지된다.
  (3) 장기 미사용 유휴설비는 세척·소독 후 청결 비닐로 랩핑하고 식별표를 부착하여 보관해야 한다.
  (4) 설비 유지보수 시 작업이 급할 경우에는 일반 공업용 윤활유를 임시로 사용해도 무방하다.
  정답: (4)
  해설: 설비 유지보수 시에는 오염을 방지하기 위해 반드시 식품용 윤활유만 지정하여 관리·사용해야 합니다. 작업이 급하다는 이유로 일반 공업용 윤활유를 임시 사용하는 것은 절대 허용되지 않습니다. (필수 의무 규정을 조건부 임시 허용으로 왜곡한 오답)
"""

QUARTER_ROTATION_PROFILES = {
    "1분기": {
        "type_code": "Type A",
        "title_tag": "1분기형 (Type A: 한계기준 및 정시 모니터링 주기·품목 구분 집중)",
        "def_focus": "해당 팀 CCP 공정이 제어하는 핵심 위해요소(생물학적·물리적)의 종류와 사전 예방적 한계기준(CL) 관리 목적",
        "mcq_focus": (
            "1) 각 CCP 공정별 정확한 한계기준(온도·시간·여과망 메쉬·검출 감도·농도/전류/분사량) 및 품목·설비별 세부 기준 차이(내수 vs 수출, 카톤 vs 병 vs 호상, 테트라 vs 콤비 등)\n"
            "2) 작업 시작 전·중·종료 후 정시 모니터링 주기 엄수 의무 (핑계형 오답: 직전 작업에서 이상이 없었거나 생산 시간이 짧을 때 시작/종료 점검 주기를 임의 생략 가능으로 왜곡)\n"
            "3) [심화 1문항]: 유사 품목·설비 간 적용 한계기준 또는 모니터링 시점 조건을 서로 뒤바꾸어 정확히 숙지해야 풀 수 있는 구분 문항"
        ),
        "ans_pattern": [3, 1, 4, 2]
    },
    "2분기": {
        "type_code": "Type B",
        "title_tag": "2분기형 (Type B: 이탈 즉시 초동 조치 및 설비·센서 대응 집중)",
        "def_focus": "한계기준 이탈 징후 발견 즉시 설비 통제와 원인 구분을 통해 오염 제품의 후속 공정 유입을 차단하는 초동 대응 원칙",
        "mcq_focus": (
            "1) 이탈 발생 순간의 즉각 초동 행동 (생산 중단, Flow diversion valve 정상 작동 확인, 표준온도계 재측정, 금속검출기 즉시 정지 등)\n"
            "2) 설비 분해 정비·교체·감도 조정 및 재가동 전 필수 재CIP·장치 멸균 절차 (핑계형 오답: 온도가 잠시 떨어졌다 회복되었거나 납기가 급할 때 CIP/정비 없이 곧바로 생산 재개 가능으로 왜곡)\n"
            "3) [심화 1문항]: '실제 온도/감도 이탈 시 조치'와 '자동온도센서 오류·밸브 정상 복귀·즉각 수리 불가 시 조치' 등 상황별 초동 분기 절차를 역전시킨 심화 문항"
        ),
        "ans_pattern": [2, 4, 1, 3]
    },
    "3분기": {
        "type_code": "Type C",
        "title_tag": "3분기형 (Type C: 부적합 의심 생산분 격리·재검·폐기 범위 집중)",
        "def_focus": "한계기준을 벗어난 시점의 공정품·완제품을 철저히 추적·격리·폐기하여 부적합 제품의 외부 출고를 원천 차단하는 무결점 제품 처리 원칙",
        "mcq_focus": (
            "1) 이탈 구간 생산분의 소급 추적 범위('이전 모니터링 시점부터 검출/고장 시점까지' 전량 재통과·분리 보관, 작업 종료 후 여과망 파손 시 '해당 생산분 전량 폐기')\n"
            "2) 유량 초과·살균 시간 미달·농도/분사량 이탈 생산분의 재살균 또는 폐기 기준 (핑계형 오답: 작업 종료 후 여과망 파손 발견 시 여과망만 새것으로 교체하면 기생산분은 정상 출고 가능으로 왜곡)\n"
            "3) [심화 1문항]: '작업 개시 전 vs 작업 종료 후 파손 시 처리 차이' 또는 '살균 시간 미달(폐기) vs 살균 시간 초과(관능·이화학검사 후 출고 결정) / 원유 적합 판정(법적 10℃ 이하 선출고 살균)' 등 제품 판정 세부 조건을 역전시킨 심화 문항"
        ),
        "ans_pattern": [4, 2, 3, 1]
    },
    "4분기": {
        "type_code": "Type D",
        "title_tag": "4분기형 (Type D: 현장 돌발 시나리오 사례 및 보고·재발방지 집중)",
        "def_focus": "현장 이상 발생 시 신속한 보고 체계 가동과 근본 원인 분석·기록 검증을 통해 동일 이탈의 재발을 방지하는 실행 중심 HACCP 관리 체계",
        "mcq_focus": (
            "1) 실제 작업 현장 돌발 사례형 질문 구성 (예: '작업 중 ~한 이상 상황이 발생했을 때 모니터링 담당자의 조치로 알맞지 않은 것은?')\n"
            "2) 이상 발생 시 정확한 보고·연락 대상(소속 팀장, 품질안전부문장/센터장, 중앙연구소장, 공무환경부문 유틸리티팀 등) 및 일별 기록 확인·원인 분석 절차 (핑계형 오답: 현장 작업자가 자체 조치 후 경미하다고 판단해 팀장·품질 부서 보고 없이 종료 가능으로 왜곡)\n"
            "3) [심화 1문항]: 복합 돌발 상황(예: 설비 즉각 수리 불가 시 공정품 분리 보관 + 수리 후 재통과 범위, 또는 유틸리티팀/공무팀 연락 분기 및 책임자 출고 승인 절차)의 선후 순서와 책임 주체를 정밀하게 묻는 심화 문항"
        ),
        "ans_pattern": [1, 3, 2, 4]
    }
}

def extract_base_team_name(team_item_str):
    """'유제품가공팀(우유)', '상온제품가공1팀[두유, 음료]' 등에서 괄호 앞 순수 소속 팀명('유제품가공팀', '상온제품가공1팀')만 추출합니다."""
    s = str(team_item_str).strip()
    if not s:
        return ""
    base = re.split(r'[\(\[（【]', s)[0].strip()
    return base if base else s

def group_active_ccp_by_base_team(ccp_df):
    """사용여부 'Y'인 CCP 마스터 데이터를 소속 팀 단위로 묶어 반환합니다."""
    if ccp_df is None or ccp_df.empty:
        return []
    active_df = ccp_df[ccp_df["사용여부"].astype(str).str.upper() != "N"].copy()
    if active_df.empty:
        return []
    active_df["슬라이드_순서"] = pd.to_numeric(active_df["슬라이드_순서"], errors="coerce").fillna(99).astype(int)
    active_df = active_df.sort_values(by=["슬라이드_순서"], kind="mergesort")
    active_df["_base_team"] = active_df["팀_품목명"].apply(extract_base_team_name)

    team_order = []
    for bt in active_df["_base_team"].tolist():
        if bt and bt not in team_order:
            team_order.append(bt)

    grouped_list = []
    for bt in team_order:
        sub = active_df[active_df["_base_team"] == bt].drop(columns=["_base_team"]).reset_index(drop=True)
        items = list(dict.fromkeys([str(x).strip() for x in sub["팀_품목명"].tolist() if str(x).strip()]))
        grouped_list.append({
            "team_name": bt,
            "sub_items": items,
            "rows_df": sub
        })
    return grouped_list

def _shuffle_mcq_options_to_target_pos(options, current_ans_num, target_ans_num, seed_str=""):
    """4지선다의 정답 선지를 지정한 번호(1~4) 위치로 이동시키고 나머지 옳은 선지 3개 순서도 시드 기반으로 섞어 기출 번호 암기를 차단합니다."""
    import random as _rnd
    if len(options) != 4:
        return options, current_ans_num
    cur_idx = max(0, min(3, int(current_ans_num) - 1))
    tgt_idx = max(0, min(3, int(target_ans_num) - 1))
    correct_opt = options[cur_idx]
    other_opts = [o for i, o in enumerate(options) if i != cur_idx]
    rng = _rnd.Random(seed_str)
    rng.shuffle(other_opts)
    new_opts = []
    o_ptr = 0
    for i in range(4):
        if i == tgt_idx:
            new_opts.append(correct_opt)
        else:
            new_opts.append(other_opts[o_ptr])
            o_ptr += 1
    return new_opts, tgt_idx + 1

def normalize_quiz_items(raw_items, max_count=5, target_ans_pattern=None, seed_prefix=""):
    """AI가 생성한 문항 JSON 배열을 10·11월 표준 양식에 맞게 정제하고 정답 번호를 고르게 분산합니다."""
    cleaned = []
    for idx, item in enumerate(raw_items[:max_count], start=1):
        q_txt = re.sub(r'^\d+[\.\)]\s*', '', str(item.get("question", "")).strip())
        def_box = str(item.get("definition_box", "")).strip().strip("[").strip("]").strip()
        q_type = str(item.get("q_type", "")).strip().upper()
        raw_opts = item.get("options", [])
        opts = []
        for opt in raw_opts:
            o_clean = re.sub(r'^\(\d+\)\s*|^\d+[\.\)]\s*', '', str(opt).strip())
            opts.append(o_clean)

        is_ox = (idx == 1 and max_count == 5) or (q_type == "OX") or (len(opts) == 2 and set(o.upper() for o in opts) <= {"O", "X"})
        if is_ox:
            opts = ["O", "X"]
            ans_num = 1
            diff_tag = str(item.get("difficulty", "기본(정의 O/X)")).strip() or "기본(정의 O/X)"
        else:
            while len(opts) < 4:
                opts.append(f"선택지 {len(opts) + 1}")
            opts = opts[:4]
            try:
                ans_num = int(re.sub(r'[^0-9]', '', str(item.get("answer_num", 1))) or 1)
            except Exception:
                ans_num = 1
            ans_num = max(1, min(4, ans_num))

            if target_ans_pattern:
                pat_idx = (idx - 2) % len(target_ans_pattern) if idx >= 2 else 0
                desired_num = target_ans_pattern[pat_idx]
                opts, ans_num = _shuffle_mcq_options_to_target_pos(
                    opts, ans_num, desired_num, seed_str=f"{seed_prefix}_{idx}_{q_txt[:15]}"
                )
            diff_tag = str(item.get("difficulty", "기본")).strip() or "기본"

        exp_txt = re.sub(r'^-\s*해설\s*:\s*|^해설\s*:\s*', '', str(item.get("explanation", "")).strip())
        cleaned.append({
            "question_no": idx,
            "q_type": "OX" if is_ox else "MCQ",
            "quarter_slot": str(item.get("quarter_slot", "")).strip(),
            "question": q_txt,
            "definition_box": def_box if is_ox else "",
            "options": opts,
            "answer_num": ans_num,
            "difficulty": diff_tag,
            "explanation": exp_txt
        })
    return cleaned

def format_quiz_text_bundle(quiz_title, answer_title, quiz_items):
    """10월·11월 정기 평가 문제 양식과 동일한 문제지 / 정답·해설지 / 통합본 텍스트를 반환합니다."""
    q_lines = [f"[{quiz_title}]"]
    a_lines = [f"[{answer_title}]"]

    for item in quiz_items:
        q_no = item["question_no"]
        q_lines.append(f"{q_no}. {item['question']}")
        if item.get("q_type") == "OX" or (q_no == 1 and item.get("definition_box")):
            if item.get("definition_box"):
                q_lines.append(f"[{item['definition_box']}]")
        for opt_i, opt_txt in enumerate(item["options"], start=1):
            q_lines.append(f"({opt_i}) {opt_txt}")
        q_lines.append("")

        if item.get("q_type") == "OX" or (q_no == 1 and len(item["options"]) == 2):
            a_lines.append(f"{q_no}. 정답: (1) O")
        else:
            a_lines.append(f"{q_no}. 정답: ({item['answer_num']})")
        a_lines.append(f"- 해설: {item['explanation']}")

    questions_only_text = "\n".join(q_lines).strip()
    answers_only_text = "\n".join(a_lines).strip()
    combined_text = f"{questions_only_text}\n\n{answers_only_text}"
    return questions_only_text, answers_only_text, combined_text

def draw_5_quiz_from_bank_pool(pool_items, quarter_key="1분기", team_name="", edu_period_str="", scope_label="", variation_no=1):
    """
    20문항 연간 문제은행 풀(정의 O/X 4문항 + 기본 4지선다 12문항 + 심화 4지선다 4문항)에서
    선택된 분기(1~4분기) 슬롯 또는 변형 회차(variation_no)에 따라 겹침 없이 5문항(1 O/X + 3 기본 + 1 심화) 시험지를 즉시 추출합니다.
    """
    import random as _rnd
    ox_pool = [it for it in pool_items if it.get("q_type") == "OX" or len(it.get("options", [])) == 2]
    mcq_pool = [it for it in pool_items if it not in ox_pool]
    hard_pool = [it for it in mcq_pool if "심화" in str(it.get("difficulty", ""))]
    basic_pool = [it for it in mcq_pool if it not in hard_pool]

    q_idx_map = {"1분기": 0, "2분기": 1, "3분기": 2, "4분기": 3}
    q_num = q_idx_map.get(quarter_key, 0)
    rng = _rnd.Random(f"{team_name}_{quarter_key}_v{variation_no}")

    if ox_pool:
        chosen_ox = dict(ox_pool[(q_num + variation_no - 1) % len(ox_pool)])
    else:
        chosen_ox = {
            "q_type": "OX",
            "difficulty": "기본(정의 O/X)",
            "question": f"다음 내용 중 '{team_name}'의 중요관리점(CCP) 공정 관리에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오.",
            "definition_box": f"{team_name}의 중요관리점 관리는 공정 중 위해요소를 한계기준 이내로 제어하고 이탈 시 즉각 조치하여 제품 안전성을 확보하는 필수 기준이다.",
            "options": ["O", "X"],
            "answer_num": 1,
            "explanation": "설명에 틀린 부분이 없으므로 정답은 O입니다."
        }

    b_copy = [dict(x) for x in basic_pool]
    h_copy = [dict(x) for x in hard_pool]
    if variation_no > 1:
        rng.shuffle(b_copy)
        rng.shuffle(h_copy)
    else:
        shift_b = (q_num * 3) % max(1, len(b_copy))
        b_copy = b_copy[shift_b:] + b_copy[:shift_b]
        shift_h = q_num % max(1, len(h_copy))
        h_copy = h_copy[shift_h:] + h_copy[:shift_h]

    picked_mcqs = b_copy[:3] + h_copy[:1]
    while len(picked_mcqs) < 4 and len(mcq_pool) > len(picked_mcqs):
        for cand in mcq_pool:
            if cand not in picked_mcqs:
                picked_mcqs.append(dict(cand))
                if len(picked_mcqs) == 4:
                    break

    rng.shuffle(picked_mcqs)

    prof = QUARTER_ROTATION_PROFILES.get(quarter_key, QUARTER_ROTATION_PROFILES["1분기"])
    pat = prof["ans_pattern"]
    pat_rot = pat[(variation_no - 1) % 4:] + pat[:(variation_no - 1) % 4]

    final_5 = []
    chosen_ox["question_no"] = 1
    chosen_ox["q_type"] = "OX"
    chosen_ox["options"] = ["O", "X"]
    chosen_ox["answer_num"] = 1
    final_5.append(chosen_ox)

    for idx_m, m_it in enumerate(picked_mcqs[:4], start=2):
        opts_shuf, new_ans = _shuffle_mcq_options_to_target_pos(
            list(m_it["options"]),
            m_it["answer_num"],
            pat_rot[idx_m - 2],
            seed_str=f"{team_name}_{quarter_key}_{variation_no}_{idx_m}"
        )
        m_copy = dict(m_it)
        m_copy["question_no"] = idx_m
        m_copy["q_type"] = "MCQ"
        m_copy["options"] = opts_shuf
        m_copy["answer_num"] = new_ans
        final_5.append(m_copy)

    quiz_title = f"{edu_period_str} {team_name} CCP 모니터링 평가 문제"
    ans_title = f"{team_name} CCP 평가 문제 정답 및 해설"
    q_txt, a_txt, c_txt = format_quiz_text_bundle(quiz_title, ans_title, final_5)
    return {
        "team_name": team_name,
        "quiz_title": quiz_title,
        "answer_title": ans_title,
        "scope_label": scope_label or team_name,
        "rotation_tag": f"연간 문제은행 추출 ({quarter_key} 무중복 세트 · 조합 #{variation_no})",
        "items": final_5,
        "questions_text": q_txt,
        "answers_text": a_txt,
        "combined_text": c_txt
    }

def export_quiz_bundles_to_excel_bytes(quiz_bundles_dict, report_header_title, bank_pools_dict=None):
    """
    출제된 5문항 시험지 세트(팀별 시트 분리)를 엑셀(.xlsx)로 내보내며,
    연간 문제은행 풀(bank_pools_dict)이 함께 존재할 경우 마지막 시트에 [연간_문제은행_전체풀]까지 통합 수록합니다.
    """
    if not OPENPYXL_AVAILABLE:
        rows_csv = []
        for b_key, b_val in quiz_bundles_dict.items():
            for it in b_val.get("items", []):
                rows_csv.append({
                    "구분": b_key,
                    "출제유형": b_val.get("rotation_tag", ""),
                    "문항번호": it["question_no"],
                    "난이도": it.get("difficulty", ""),
                    "문제": it["question"],
                    "정의지문": it.get("definition_box", ""),
                    "선지": " / ".join([f"({i+1}) {o}" for i, o in enumerate(it["options"])]),
                    "정답": "(1) O" if it.get("q_type") == "OX" else f"({it['answer_num']})",
                    "해설": it["explanation"]
                })
        return pd.DataFrame(rows_csv).to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

    out = io.BytesIO()
    wb = openpyxl.Workbook()
    default_ws = wb.active

    navy_fill = XlPatternFill("solid", fgColor="1E3A5F")
    slate_fill = XlPatternFill("solid", fgColor="334E68")
    ans_fill = XlPatternFill("solid", fgColor="FEF2F2")
    zebra_fill = XlPatternFill("solid", fgColor="F8FAFC")
    white_fill = XlPatternFill("solid", fgColor="FFFFFF")
    thin = XlSide(style="thin", color="CBD5E1")
    border_all = XlBorder(left=thin, right=thin, top=thin, bottom=thin)

    used_sheet_names = set()
    for idx_b, (bundle_key, bundle_data) in enumerate(quiz_bundles_dict.items()):
        safe_sname = re.sub(r'[\\/*?:\[\]]', '_', str(bundle_key))[:28] or f"평가문제_{idx_b+1}"
        while safe_sname in used_sheet_names:
            safe_sname = f"{safe_sname[:25]}_{idx_b+1}"
        used_sheet_names.add(safe_sname)

        ws = default_ws if idx_b == 0 else wb.create_sheet(title=safe_sname)
        ws.title = safe_sname

        rot_info = bundle_data.get("rotation_tag", "")
        rot_suffix = f"  [{rot_info}]" if rot_info else ""
        ws.merge_cells("A1:G1")
        ws["A1"] = f"{report_header_title} — {bundle_data.get('quiz_title', bundle_key)}{rot_suffix}"
        ws["A1"].font = XlFont(name="맑은 고딕", size=12.5, bold=True, color="FFFFFF")
        ws["A1"].fill = navy_fill
        ws["A1"].alignment = XlAlignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[1].height = 32

        cols = ["문항", "난이도", "문제 및 정의 지문", "보기 (1)~(4)", "정답", "상세 해설", "대상 범위"]
        ws.row_dimensions[2].height = 26
        for c_i, cname in enumerate(cols, start=1):
            c = ws.cell(row=2, column=c_i, value=cname)
            c.font = XlFont(name="맑은 고딕", size=10, bold=True, color="FFFFFF")
            c.fill = slate_fill
            c.alignment = XlAlignment(horizontal="center", vertical="center")
            c.border = border_all

        items = bundle_data.get("items", [])
        scope_str = bundle_data.get("scope_label", bundle_key)
        for r_offset, it in enumerate(items):
            r_num = 3 + r_offset
            q_full = it["question"]
            if (it.get("q_type") == "OX" or it["question_no"] == 1) and it.get("definition_box"):
                q_full = f"{q_full}\n\n[{it['definition_box']}]"
            opts_joined = "\n".join([f"({i+1}) {o}" for i, o in enumerate(it["options"])])
            ans_disp = "(1) O" if (it.get("q_type") == "OX" or len(it["options"]) == 2) else f"({it['answer_num']})"

            row_vals = [it["question_no"], it.get("difficulty", "기본"), q_full, opts_joined, ans_disp, it["explanation"], scope_str]
            bg = zebra_fill if r_offset % 2 == 1 else white_fill
            for c_i, val in enumerate(row_vals, start=1):
                cell = ws.cell(row=r_num, column=c_i, value=val)
                cell.border = border_all
                cell.fill = ans_fill if c_i == 5 else bg
                is_center = c_i in (1, 2, 5, 7)
                cell.alignment = XlAlignment(horizontal="center" if is_center else "left", vertical="center", wrap_text=True)
                cell.font = XlFont(
                    name="맑은 고딕",
                    size=10 if c_i != 5 else 11,
                    bold=(c_i in (1, 5)),
                    color="B91C1C" if c_i == 5 else "1E293B"
                )
            ws.row_dimensions[r_num].height = 104 if len(it["options"]) > 2 else 84

        widths = [8, 14, 48, 54, 11, 56, 26]
        for c_i, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(c_i)].width = w

    if bank_pools_dict:
        ws_bank = wb.create_sheet(title="연간_문제은행_전체풀")
        ws_bank.merge_cells("A1:H1")
        ws_bank["A1"] = f"{report_header_title} — 소속 팀별 연간 CCP 문제은행 마스터 풀 (1~4분기 무중복 순환용)"
        ws_bank["A1"].font = XlFont(name="맑은 고딕", size=13, bold=True, color="FFFFFF")
        ws_bank["A1"].fill = navy_fill
        ws_bank["A1"].alignment = XlAlignment(horizontal="left", vertical="center", indent=1)
        ws_bank.row_dimensions[1].height = 32

        b_cols = ["소속 팀", "풀 번호", "권장 분기", "문항 유형/난이도", "문제 및 정의 지문", "보기", "정답", "상세 해설"]
        ws_bank.row_dimensions[2].height = 26
        for c_i, cname in enumerate(b_cols, start=1):
            c = ws_bank.cell(row=2, column=c_i, value=cname)
            c.font = XlFont(name="맑은 고딕", size=10, bold=True, color="FFFFFF")
            c.fill = slate_fill
            c.alignment = XlAlignment(horizontal="center", vertical="center")
            c.border = border_all

        cur_r = 3
        for t_nm, pool_obj in bank_pools_dict.items():
            p_items = pool_obj.get("pool_items", [])
            for p_idx, it in enumerate(p_items, start=1):
                q_full = f"{it['question']}\n\n[{it['definition_box']}]" if it.get("definition_box") else it["question"]
                opts_j = "\n".join([f"({i+1}) {o}" for i, o in enumerate(it["options"])])
                ans_d = "(1) O" if it.get("q_type") == "OX" else f"({it['answer_num']})"
                q_slot = it.get("quarter_slot") or f"{((p_idx - 1) % 4) + 1}분기 권장"
                r_vals = [t_nm, p_idx, q_slot, it.get("difficulty", "기본"), q_full, opts_j, ans_d, it["explanation"]]
                bg = zebra_fill if cur_r % 2 == 0 else white_fill
                for c_i, val in enumerate(r_vals, start=1):
                    cell = ws_bank.cell(row=cur_r, column=c_i, value=val)
                    cell.border = border_all
                    cell.fill = ans_fill if c_i == 7 else bg
                    cell.alignment = XlAlignment(horizontal="center" if c_i in (1, 2, 3, 4, 7) else "left", vertical="center", wrap_text=True)
                    cell.font = XlFont(name="맑은 고딕", size=9.5, bold=(c_i in (1, 7)), color="B91C1C" if c_i == 7 else "1E293B")
                ws_bank.row_dimensions[cur_r].height = 92
                cur_r += 1

        b_widths = [18, 9, 14, 16, 48, 52, 10, 54]
        for c_i, w in enumerate(b_widths, start=1):
            ws_bank.column_dimensions[get_column_letter(c_i)].width = w

    wb.save(out)
    out.seek(0)
    return out.getvalue()

def load_ccp_bank_pools_from_excel(uploaded_file):
    """이전에 다운로드해 둔 통합 엑셀 파일의 [연간_문제은행_전체풀] 시트를 다시 읽어와 1년 내내 재사용할 수 있게 복원합니다."""
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    xls = pd.ExcelFile(io.BytesIO(raw_bytes))
    if "연간_문제은행_전체풀" not in xls.sheet_names:
        raise ValueError("업로드한 엑셀 파일 내에 '연간_문제은행_전체풀' 시트가 없습니다.")
    df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name="연간_문제은행_전체풀", header=1)
    restored = {}
    for _, r in df.iterrows():
        t_nm = str(r.get("소속 팀", "")).strip()
        if not t_nm or t_nm == "nan":
            continue
        q_raw = str(r.get("문제 및 정의 지문", "")).strip()
        def_box = ""
        m_box = re.search(r'\[([^\[\]]+)\]\s*$', q_raw)
        if m_box:
            def_box = m_box.group(1).strip()
            q_main = q_raw[:m_box.start()].strip()
        else:
            q_main = q_raw
        opts_lines = [
            re.sub(r'^\(\d+\)\s*', '', ln.strip())
            for ln in str(r.get("보기", "")).split("\n")
            if ln.strip()
        ]
        is_ox = (len(opts_lines) == 2 and set(o.upper() for o in opts_lines) <= {"O", "X"})
        ans_raw = str(r.get("정답", "1"))
        ans_n = 1 if is_ox else max(1, min(4, int(re.sub(r'[^0-9]', '', ans_raw) or 1)))
        item_obj = {
            "question_no": int(pd.to_numeric(r.get("풀 번호", 1), errors="coerce") or 1),
            "q_type": "OX" if is_ox else "MCQ",
            "quarter_slot": str(r.get("권장 분기", "")).strip(),
            "difficulty": str(r.get("문항 유형/난이도", "기본")).strip(),
            "question": q_main,
            "definition_box": def_box if is_ox else "",
            "options": ["O", "X"] if is_ox else (opts_lines[:4] if len(opts_lines) >= 4 else opts_lines + [""] * (4 - len(opts_lines))),
            "answer_num": ans_n,
            "explanation": str(r.get("상세 해설", "")).strip()
        }
        restored.setdefault(t_nm, {"team_name": t_nm, "scope_label": t_nm, "pool_items": []})["pool_items"].append(item_obj)
    return restored

def generate_monthly_hygiene_quiz(slides_data, edu_month_label, topic):
    """[월간 정기 위생교육 전용] 확정된 본론 슬라이드 내용만 기반으로 10·11월 동일 수준의 5문항을 출제합니다."""
    client = get_genai_client(GEMINI_API_KEY)
    body_slides = [
        s for s in (slides_data or [])
        if s.get("layout") not in ("INTRO_1TOP_3BOT", "INTRO_4GRID", "OUTRO_EVENT")
    ]
    slides_dump = []
    for idx, s in enumerate(body_slides, start=1):
        cards_str = json.dumps(s.get("cards", []), ensure_ascii=False)
        tbl_str = json.dumps({"headers": s.get("table_headers", []), "rows": s.get("table_rows", [])}, ensure_ascii=False)
        slides_dump.append(
            f"[슬라이드 {idx}: {s.get('title', '')}]\n"
            f"- 요약/본문: {s.get('content', '')} / {s.get('bottom_summary', '')}\n"
            f"- 카드: {cards_str}\n"
            f"- 표: {tbl_str}\n"
            f"- 대본: {s.get('script', '')}"
        )
    joined_source = "\n\n".join(slides_dump)

    prompt = f"""
    당신은 연세유업 아산공장 식품안전팀의 월간 정기 위생교육 평가 출제 위원입니다.
    아래 제공된 '{edu_month_label} 정기 위생교육 ({topic})' 슬라이드 및 대본 내용만을 100% 근거로 삼아, 정확히 **5문항**의 평가 문제와 정답·해설을 출제하십시오.
    (슬라이드에 없는 외부 법조항이나 임의의 수치를 절대 추정·창작하지 마십시오.)

    {QUIZ_STYLE_ANCHOR_EXAMPLES}

    [절대 출제 규칙 — 10월·11월 기출 수준 100% 고정]:
    1. **1번 문항 (핵심 정의 O/X 고정):**
       - `question`: "다음 내용 중 '{topic}'에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오." 형태로 작성하십시오.
       - `definition_box`: 이번 교육 주제의 목적과 핵심 정의를 틀린 부분 없이 정확하고 완결된 1~2문장으로 작성하십시오.
       - `options`: ["O", "X"], `answer_num`: 반드시 `1` (정답은 무조건 (1) O 고정).
    2. **2~5번 문항 (전 문항 4지선다 부정형 질문 고정):**
       - 응시자가 4개 지문을 끝까지 읽으며 자연스럽게 학습하도록 2~5번 모두 부정형으로 질문하고, 질문 어미를 아래 4종으로 고르게 배분하십시오:
         * 2번: `~에 대한 설명으로 틀린 것은?`
         * 3번: `~에 대한 설명으로 맞지 않는 것은?`
         * 4번: `~에 대한 설명으로 알맞지 않은 것은?`
         * 5번: `~관리 수칙으로 해당하지 않는 것은?`
       - 치사한 숫자·단어 말장난(예: 540 Lux를 520 Lux로 바꾸기 등)은 절대 금지합니다.
    3. **난이도 배분 공식 (`기본 통과형 3문항 + 변별력 심화형 1문항`):**
       - **2~5번 중 3문항 (`"difficulty": "기본"`):** 교육을 정상 수강한 직원이면 누구나 통과할 수 있도록, 필수 의무·절대 금지 수칙에 현장 핑계(`작업이 급할 경우`, `적재 공간이 부족할 경우`, `외부 날씨가 추울 때`, `냄새가 심할 경우`, `즉시 치울 수만 있다면` 등)를 붙여 `"예외적으로 허용된다"`, `"임시로 사용해도 무방하다"`, `"점검을 생략해도 된다"` 식으로 왜곡한 오답 선지 1개를 배치하십시오.
       - **2~5번 중 1문항 (`"difficulty": "심화"`):** 교육을 주의 깊게 들어야 구분할 수 있도록 단순 핑계가 아니라 **관리 원리·구역 간 흐름 방향·센서/설비 위치·선후 절차의 개념을 역전**시킨 변별력 있는 오답 선지 1개를 배치하십시오.
    4. **해설(`explanation`) 작성 규칙:**
       - 원칙상 지켜야 할 올바른 관리 기준과 이유를 먼저 설명하고, 해당 오답 선지가 어떤 필수 의무/절대 금지 규정을 예외 허용이나 개념 역전으로 왜곡했는지 2~3문장으로 명확히 해설하십시오.

    [이번 달 교육 슬라이드 원문 데이터]:
    {joined_source}

    반드시 아래 순수 JSON 배열(정확히 5개 객체)로만 출력하십시오 (축약 절대 금지):
    [
      {{
        "question_no": 1,
        "q_type": "OX",
        "difficulty": "기본(정의 O/X)",
        "question": "다음 내용 중 '...'에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오.",
        "definition_box": "핵심 정의 1~2문장",
        "options": ["O", "X"],
        "answer_num": 1,
        "explanation": "올바른 정의 설명 및 정답 O 사유"
      }},
      {{
        "question_no": 2,
        "q_type": "MCQ",
        "difficulty": "기본",
        "question": "...에 대한 설명으로 틀린 것은?",
        "definition_box": "",
        "options": ["선지1", "선지2", "선지3", "선지4"],
        "answer_num": 4,
        "explanation": "원칙 설명 및 왜곡 포인트 해설"
      }}
    ]
    """
    cfg = types.GenerateContentConfig(temperature=0.25, max_output_tokens=16384)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=PLANNING_MODEL, contents=prompt, config=cfg)
            raw_j = re.sub(r'^```json\s*|\s*```$', '', resp.text.strip(), flags=re.MULTILINE).strip()
            parsed = json.loads(raw_j)
            items = normalize_quiz_items(parsed, max_count=5, target_ans_pattern=[4, 3, 2, 1], seed_prefix=f"hyg_{edu_month_label}_{time.time()}")
            quiz_title = f"{edu_month_label} 정기 위생교육 평가 문제"
            ans_title = "위생교육 평가 문제 정답 및 해설"
            q_txt, a_txt, c_txt = format_quiz_text_bundle(quiz_title, ans_title, items)
            return {
                "quiz_title": quiz_title,
                "answer_title": ans_title,
                "scope_label": f"전 직원 공통 ({topic})",
                "rotation_tag": "10·11월 기출 표준형",
                "items": items,
                "questions_text": q_txt,
                "answers_text": a_txt,
                "combined_text": c_txt
            }, None
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
                continue
            return None, f"위생교육 평가 문제 생성 오류: {e}"

def generate_single_team_ccp_quiz(team_group_info, edu_period_str, quarter_key="1분기", prev_avoid_text="", variation_no=1):
    """
    [방식 1: 분기 연동 4종 출제 각도 자동 로테이션 출제기]
    - 선택한 분기(1분기 Type A ~ 4분기 Type D)에 따라 질문 각도·사례형 지문·오답 함정·정답 번호 배열이 완전히 달라집니다.
    - 이전 분기 기출 텍스트(`prev_avoid_text`)가 입력되면 동일한 질문이나 동일한 오답 함정 재사용을 원천 차단합니다.
    """
    client = get_genai_client(GEMINI_API_KEY)
    team_name = team_group_info["team_name"]
    sub_items = team_group_info["sub_items"]
    rows_df = team_group_info["rows_df"]
    rot_prof = QUARTER_ROTATION_PROFILES.get(quarter_key, QUARTER_ROTATION_PROFILES["1분기"])

    ccp_records_dump = []
    for idx_r, (_, r) in enumerate(rows_df.iterrows(), start=1):
        ccp_records_dump.append(
            f"[항목 {idx_r}] 팀·품목명: {r.get('팀_품목명', '')} | 구분: {r.get('구분', '')} | 공정명: {r.get('CCP 공정명', '')}\n"
            f"- 위해요소: {r.get('위해요소', '')}\n"
            f"- 한계기준(CL): {r.get('한계기준', '')}\n"
            f"- 모니터링 방법 및 주기: {r.get('모니터링 방법 및 주기', '')}\n"
            f"- 한계기준 이탈 시 개선조치:\n{r.get('한계기준 이탈 시 개선조치', '')}\n"
            f"- 추가 적용 주석: {r.get('슬라이드 하단 주석', '')}"
        )
    team_ccp_dump_str = "\n\n".join(ccp_records_dump)
    sub_items_str = ", ".join(sub_items)

    avoid_block = ""
    if str(prev_avoid_text).strip():
        avoid_block = (
            "\n    [이전 분기 기출 중복 회피 지시 (절대 준수)]:\n"
            "    아래에 첨부된 이전 분기 기출 문제와 똑같은 질문 문장이나 동일한 오답 함정(왜곡 포인트)을 절대 반복 출제하지 말고, 같은 CCP 기준표 내의 다른 절차·다른 상황 각도로 새롭게 출제하십시오:\n"
            f"    --- 이전 기출 내역 ---\n{str(prev_avoid_text)[:3500]}\n    ---------------------\n"
        )

    prompt = f"""
    당신은 연세유업 아산공장 식품안전팀의 CCP 모니터링 담당자 숙지도 검증 출제 위원입니다.
    아래 제공된 **`{team_name}` 소속 CCP 마스터 기준표** 내용만을 100% 사용하여 `{team_name}` 모니터링 담당자용 평가 문제 정확히 **5문항**을 출제하십시오. (출제 변형 시드: #{variation_no})

    [중요 격리 원칙 — PART 1 이론 및 타 부서 내용 출제 절대 금지]:
    - 일반 HACCP 개론(7원칙 12절차, 스마트 HACCP 등 PART 1 이론)이나 다른 팀의 공정은 단 한 글자도 출제하지 마십시오!
    - 오직 아래 `[{team_name} 전용 CCP 마스터 데이터]`에 적힌 공정, 위해요소, 한계기준, 모니터링 주기, 이탈 시 개선조치, 적용 주석에서만 5문항 전부를 출제하십시오.
    - `{team_name}` 안에 여러 품목이나 설비(예: `{sub_items_str}`, 테트라/콤비, 내수/수출, 카톤/병/호상 등)가 있다면 질문이나 선지에 **어떤 품목·설비 기준인지 명확히 표기**하십시오.

    [이번 분기 전용 출제 렌즈 — {rot_prof['title_tag']}]:
    연 4회 분기 교육마다 문제가 겹치지 않도록 이번 출제는 반드시 아래 포커스를 집중 공략하여 문항을 설계하십시오!
    - **1번 O/X 정의 초점:** {rot_prof['def_focus']}
    - **2~5번 4지선다 중점 출제 각도:**
    {rot_prof['mcq_focus']}
    {avoid_block}
    {QUIZ_STYLE_ANCHOR_EXAMPLES}

    [문항별 고정 설계 규칙]:
    1. **1번 문항 (해당 팀 CCP 정의 O/X 고정):**
       - `question`: "다음 내용 중 '{team_name}'의 중요관리점(CCP) 관리에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오."
       - `definition_box`: 이번 분기 초점({rot_prof['def_focus']})을 살려 `{team_name}`의 실제 공정과 위해요소 제어 원칙을 틀린 부분 없이 1~2문장으로 정확히 요약하십시오.
       - `options`: ["O", "X"], `answer_num`: 반드시 `1` (정답은 무조건 (1) O 고정).
    2. **2~5번 문항 (전 문항 4지선다 부정형 질문 고정 + 숫자 말장난 금지):**
       - 질문 어미는 모두 부정형(`~틀린 것은?`, `~맞지 않는 것은?`, `~알맞지 않은 것은?`, `~해당하지 않는 것은?`)으로 작성하십시오.
       - 미세한 숫자 비틀기(예: 130℃를 128℃로 바꾸기)는 금지하며, 수치 언급 시 원문 수치를 정확히 적으십시오.
       - **3문항(`"difficulty": "기본"`)**은 필수 절차를 현장 핑계로 예외 허용·생략 무방이라 왜곡하고, **1문항(`"difficulty": "심화"`)**은 위 분기 포커스의 상황별 분기 조건·선후 절차를 역전시켜 변별력을 확보하십시오.
    3. **해설(`explanation`) 작성 규칙:**
       - 해당 팀 매뉴얼의 정확한 원칙과 왜 해당 선지가 잘못되었는지 2~3문장으로 명쾌하게 해설하십시오.

    [{team_name} 전용 CCP 마스터 데이터 (대상 품목군: {sub_items_str})]:
    {team_ccp_dump_str}

    반드시 아래 순수 JSON 배열(정확히 5개 객체)로만 출력하십시오 (축약 절대 금지):
    [
      {{
        "question_no": 1,
        "q_type": "OX",
        "difficulty": "기본(정의 O/X)",
        "question": "다음 내용 중 '{team_name}'의 중요관리점(CCP) 관리에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오.",
        "definition_box": "정의 지문 1~2문장",
        "options": ["O", "X"],
        "answer_num": 1,
        "explanation": "해설 문장"
      }},
      {{
        "question_no": 2,
        "q_type": "MCQ",
        "difficulty": "기본",
        "question": "...",
        "definition_box": "",
        "options": ["선지1", "선지2", "선지3", "선지4"],
        "answer_num": 3,
        "explanation": "해설 문장"
      }}
    ]
    """
    cfg = types.GenerateContentConfig(temperature=0.35, max_output_tokens=16384)
    pat_base = rot_prof["ans_pattern"]
    pat_shifted = pat_base[(variation_no - 1) % 4:] + pat_base[:(variation_no - 1) % 4]

    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=PLANNING_MODEL, contents=prompt, config=cfg)
            raw_j = re.sub(r'^```json\s*|\s*```$', '', resp.text.strip(), flags=re.MULTILINE).strip()
            parsed = json.loads(raw_j)
            items = normalize_quiz_items(
                parsed,
                max_count=5,
                target_ans_pattern=pat_shifted,
                seed_prefix=f"{team_name}_{quarter_key}_v{variation_no}_{time.time()}"
            )
            quiz_title = f"{edu_period_str} {team_name} CCP 모니터링 평가 문제"
            ans_title = f"{team_name} CCP 평가 문제 정답 및 해설"
            q_txt, a_txt, c_txt = format_quiz_text_bundle(quiz_title, ans_title, items)
            return {
                "team_name": team_name,
                "quiz_title": quiz_title,
                "answer_title": ans_title,
                "scope_label": sub_items_str,
                "rotation_tag": rot_prof["title_tag"],
                "items": items,
                "questions_text": q_txt,
                "answers_text": a_txt,
                "combined_text": c_txt
            }, None
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
                continue
            return None, f"{team_name} CCP 평가 문제 생성 오류: {e}"

def generate_team_ccp_annual_bank_pool(team_group_info, year_int):
    """
    [방식 2: 소속 팀별 연간 20문항(1~4분기 무중복 4세트 분량) 문제은행 마스터 풀 일괄 구축기]
    - 한 팀의 CCP 데이터에서 4가지 분기 각도(Type A~D)를 모두 망라하여
      '정의형 O/X 4문항 + 기본 통과형 4지선다 12문항 + 변별력 심화형 4지선다 4문항 = 총 20문항'을 서로 겹치지 않게 한 번에 생성합니다.
    """
    client = get_genai_client(GEMINI_API_KEY)
    team_name = team_group_info["team_name"]
    sub_items = team_group_info["sub_items"]
    rows_df = team_group_info["rows_df"]

    ccp_records_dump = []
    for idx_r, (_, r) in enumerate(rows_df.iterrows(), start=1):
        ccp_records_dump.append(
            f"[항목 {idx_r}] 팀·품목명: {r.get('팀_품목명', '')} | 구분: {r.get('구분', '')} | 공정명: {r.get('CCP 공정명', '')}\n"
            f"- 위해요소: {r.get('위해요소', '')}\n"
            f"- 한계기준(CL): {r.get('한계기준', '')}\n"
            f"- 모니터링 방법 및 주기: {r.get('모니터링 방법 및 주기', '')}\n"
            f"- 한계기준 이탈 시 개선조치:\n{r.get('한계기준 이탈 시 개선조치', '')}\n"
            f"- 추가 적용 주석: {r.get('슬라이드 하단 주석', '')}"
        )
    team_ccp_dump_str = "\n\n".join(ccp_records_dump)
    sub_items_str = ", ".join(sub_items)

    prompt = f"""
    당신은 연세유업 아산공장 식품안전팀의 연간 CCP 문제은행 구축 위원입니다.
    아래 **`{team_name}` 전용 CCP 마스터 데이터**만을 100% 사용하여, {year_int}년 1분기~4분기(연 4회) 동안 단 한 문제도 겹치지 않고 순환 출제할 수 있는 **총 20문항의 연간 문제은행 풀(Pool)**을 구축하십시오.

    [절대 격리 및 팩트 무결성 원칙]:
    - PART 1 일반 이론이나 타 팀 공정은 절대 포함하지 마십시오. 오직 `{team_name}` CCP 데이터에 있는 사실만 사용하십시오.
    - 미세한 숫자 장난은 금지하며, 현장 상황 시나리오·작업 전/중/후 시점·설비/센서 분기·격리/폐기 범위·보고 체계를 다양하게 변주하여 20문항이 서로 다른 각도를 묻도록 설계하십시오.

    [연간 20문항 정확 구성 비율 (1~4분기 4세트 완비)]:
    1. **1~4번 (총 4문항 — `"q_type": "OX"`, `"difficulty": "기본(정의 O/X)"`, 정답 모두 `1`번 O 고정):**
       - 1번(`"quarter_slot": "1분기 권장"`): 위해요소 및 한계기준 관리 목적 정의
       - 2번(`"quarter_slot": "2분기 권장"`): 이탈 시 초동 통제 및 설비·센서 대응 목적 정의
       - 3번(`"quarter_slot": "3분기 권장"`): 부적합 의심 생산분 격리·재검·폐기 무결성 정의
       - 4번(`"quarter_slot": "4분기 권장"`): 이상 발생 시 즉시 보고·기록 확인·재발 방지 체계 정의
    2. **5~16번 (총 12문항 — `"q_type": "MCQ"`, `"difficulty": "기본"`, 부정형 4지선다):**
       - 5~7번(`1분기 권장`): 한계기준 및 정시 모니터링 주기 관련 기본 통과형 3문항
       - 8~10번(`2분기 권장`): 이탈 시 초동 정지·밸브·센서·재CIP 관련 기본 통과형 3문항
       - 11~13번(`3분기 권장`): 생산분 격리·재통과·폐기 범위 관련 기본 통과형 3문항
       - 14~16번(`4분기 권장`): 현장 돌발 사례 및 팀장/부문장/유틸리티팀 보고·기록 검증 관련 기본 통과형 3문항
    3. **17~20번 (총 4문항 — `"q_type": "MCQ"`, `"difficulty": "심화"`, 부정형 4지선다):**
       - 17번(`1분기 권장`), 18번(`2분기 권장`), 19번(`3분기 권장`), 20번(`4분기 권장`)으로 배정하되, 매뉴얼의 세부 상황 분기(실제 이탈 vs 센서 오류, 작업 전 vs 종료 후 파손, 시간 미달 vs 초과 판정, 감도 이상 vs 고장 수리 불가 등 해당 팀 실제 분기 조건)를 정밀하게 구분해야 풀 수 있는 변별력 문항 4개를 설계하십시오.

    [{team_name} 전용 CCP 마스터 데이터 (대상 품목군: {sub_items_str})]:
    {team_ccp_dump_str}

    반드시 아래 순수 JSON 배열(정확히 20개 객체)로만 출력하십시오 (축약 절대 금지):
    [
      {{
        "question_no": 1,
        "q_type": "OX",
        "quarter_slot": "1분기 권장",
        "difficulty": "기본(정의 O/X)",
        "question": "다음 내용 중 '{team_name}'의 중요관리점(CCP) 관리에 대한 설명으로 틀린 부분이 있다면 X, 없다면 O를 고르시오.",
        "definition_box": "정의 지문",
        "options": ["O", "X"],
        "answer_num": 1,
        "explanation": "해설"
      }},
      {{
        "question_no": 5,
        "q_type": "MCQ",
        "quarter_slot": "1분기 권장",
        "difficulty": "기본",
        "question": "...에 대한 설명으로 틀린 것은?",
        "definition_box": "",
        "options": ["선지1", "선지2", "선지3", "선지4"],
        "answer_num": 2,
        "explanation": "해설"
      }}
    ]
    """
    cfg = types.GenerateContentConfig(temperature=0.35, max_output_tokens=32768)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=PLANNING_MODEL, contents=prompt, config=cfg)
            raw_j = re.sub(r'^```json\s*|\s*```$', '', resp.text.strip(), flags=re.MULTILINE).strip()
            parsed = json.loads(raw_j)
            pool_items = normalize_quiz_items(
                parsed,
                max_count=20,
                target_ans_pattern=[3, 1, 4, 2, 2, 4, 1, 3],
                seed_prefix=f"bank_{team_name}_{year_int}"
            )
            return {
                "team_name": team_name,
                "scope_label": sub_items_str,
                "pool_items": pool_items
            }, None
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
                continue
            return None, f"{team_name} 연간 문제은행 생성 오류: {e}"
def render_quiz_tab_ui(is_haccp_mode, cur_period_label, cur_month_only, cur_file_tag, cur_topic_ref, today_dt):
    """
    [4번 탭 전용 UI]
    - 월간 위생교육: 10·11월 기출 수준 5문항 자동 출제·복사·엑셀 다운로드
    - 분기 HACCP 교육: [방식 1. 분기 연동 4종 각도 로테이션 즉시 출제 + 이전 기출 중복 회피] 및
                      [방식 2. 소속 팀별 연간 20문항 문제은행 구축·엑셀 백업/복원·분기별 무중복 5문항 즉시 추첨] 하이브리드 지원
    """
    if not is_haccp_mode:
        st.markdown(f"### 📝 월간 정기 위생교육 평가 문제 자동 출제 ({cur_period_label} · 10~11월 기출 수준 고정)")
        st.caption("출제 공식: **1번 정의형 O/X(정답 O 고정)** + **2~5번 전 문항 부정형 4지선다(기본 통과형 3문항 + 변별력 심화형 1문항)** · 치사한 숫자 말장난 배제")

        if not st.session_state.get("slides_data"):
            st.info("먼저 [1번 탭]에서 이번 달 위생교육 슬라이드를 생성해 주시면, 해당 교육 내용에 100% 기반하여 5문항이 자동 출제됩니다.")
        else:
            if st.button("🚀 이번 달 위생교육 평가 문제(5문항) 자동 출제 / 다른 조합으로 재출제", type="primary", use_container_width=True):
                with st.spinner(f"확정된 {cur_period_label} 슬라이드 본문을 기반으로 10·11월 기출 수준의 5문항을 설계하고 있습니다..."):
                    q_bundle, q_err = generate_monthly_hygiene_quiz(
                        st.session_state["slides_data"],
                        cur_month_only,
                        cur_topic_ref
                    )
                if q_err:
                    st.error(q_err)
                else:
                    st.session_state["hygiene_quiz_bundle"] = q_bundle
                    st.success("✅ 월간 위생교육 평가 문제 5문항 및 정답·해설 출제가 완료되었습니다!")

            hyg_bundle = st.session_state.get("hygiene_quiz_bundle")
            if hyg_bundle:
                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    xl_quiz_bytes = export_quiz_bundles_to_excel_bytes(
                        {f"{cur_month_only}_위생교육": hyg_bundle},
                        f"연세유업 {cur_period_label} 위생교육 평가"
                    )
                    q_ext = "xlsx" if OPENPYXL_AVAILABLE else "csv"
                    st.download_button(
                        label=f"📥 평가 문제 + 정답·해설 엑셀(.{q_ext}) 다운로드",
                        data=xl_quiz_bytes,
                        file_name=f"연세유업_{cur_file_tag}_평가문제.{q_ext}",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if OPENPYXL_AVAILABLE else "text/csv",
                        use_container_width=True
                    )
                with dl_c2:
                    st.download_button(
                        label="📥 문제지 + 정답·해설 통합 텍스트(.txt) 다운로드",
                        data=hyg_bundle["combined_text"].encode("utf-8-sig"),
                        file_name=f"연세유업_{cur_file_tag}_평가문제.txt",
                        mime="text/plain",
                        use_container_width=True
                    )

                col_q_left, col_q_right = st.columns(2)
                with col_q_left:
                    st.markdown("#### 📋 수강생 배포용 문제지 (우측 상단 복사 아이콘 클릭)")
                    st.code(hyg_bundle["questions_text"], language="text")
                with col_q_right:
                    st.markdown("#### ✅ 관리자용 정답 및 상세 해설")
                    st.code(hyg_bundle["answers_text"], language="text")
    else:
        team_groups = group_active_ccp_by_base_team(st.session_state.get("ccp_master_df"))
        h_q_year = st.session_state.get("hac_year", int(today_dt.year))
        h_q_quarter = st.session_state.get("hac_q", f"{(int(today_dt.month)-1)//3 + 1}분기")
        h_q_month = st.session_state.get("hac_month", int(today_dt.month))
        h_q_period = f"{h_q_year}년 {h_q_quarter}({h_q_month}월)"

        st.markdown(f"### 🛡️ 소속 팀별 CCP 전용 평가 문제 하이브리드 출제 시스템 ({h_q_period})")
        st.info(
            f"• **출제 범위 100% 격리:** PART 1 일반 이론 및 타 팀 공정은 일절 출제하지 않고, **오직 각 소속 팀의 CCP 공정·한계기준·모니터링·이탈 시 개선조치**에서만 출제합니다.\n"
            f"• **소속 팀 자동 묶음 (총 {len(team_groups)}개 팀):** "
            + (" / ".join([f"**{g['team_name']}**({len(g['rows_df'])}개 CCP)" for g in team_groups]) if team_groups else "활성 팀 없음")
        )

        if not team_groups:
            st.warning("[1번 탭] Step 2의 CCP 마스터 표에 사용여부 'Y'인 팀 데이터가 없습니다.")
            return

        ccp_quiz_mode = st.radio(
            "🔄 분기별 기출 중복 방지 출제 방식 선택:",
            [
                "방식 1. 분기별 출제 각도 자동 로테이션 (1분기 한계기준·주기 / 2분기 이탈 초동·설비 / 3분기 생산분 격리·폐기 / 4분기 현장 돌발 사례형)",
                "방식 2. 연간 문제은행(팀당 20문항 풀) 구축 & 무중복 5문항 즉시 추첨 (1회 구축 후 엑셀 저장·재업로드로 1년 4분기 완전 무중복 운영)"
            ],
            index=0,
            key="ccp_hybrid_mode_radio"
        )

        q_list = ["1분기", "2분기", "3분기", "4분기"]
        default_rot_idx = q_list.index(h_q_quarter) if h_q_quarter in q_list else 0

        # -----------------------------------------------------
        # [방식 1] 분기별 4종 출제 각도 로테이션 + 이전 기출 회피
        # -----------------------------------------------------
        if "방식 1" in ccp_quiz_mode:
            rc1, rc2 = st.columns([1.3, 1.0])
            with rc1:
                chosen_rot_q = st.selectbox(
                    "적용할 출제 각도(렌즈) 선택 (상단 교육 분기와 자동 연동되며 수동 변경도 가능):",
                    q_list,
                    index=default_rot_idx,
                    format_func=lambda k: QUARTER_ROTATION_PROFILES[k]["title_tag"],
                    key="ccp_rot_lens_sel"
                )
            with rc2:
                rot_var_no = int(st.session_state.get("ccp_quiz_var_counter", 1))
                st.caption(f"현재 출제 변형 시드: **조합 #{rot_var_no}** (재출제할 때마다 정답 번호 배열과 질문 변형이 자동 회전됩니다)")

            with st.expander("🚫 이전 분기 기출 문제 붙여넣기 (선택 · 입력 시 동일한 질문 및 동일 오답 함정 출제 원천 차단)"):
                prev_avoid_input = st.text_area(
                    "직전 분기에 출제했던 문제 텍스트를 붙여넣으시면 AI가 겹치지 않는 다른 절차·상황 각도로 출제합니다:",
                    height=110,
                    placeholder="예: 지난 분기 문제 텍스트 복사 후 붙여넣기 (비워두어도 분기별 Type A~D 렌즈에 따라 자동 분리 출제됩니다)",
                    key="ccp_prev_avoid_txt"
                )

            b_c1, b_c2 = st.columns([1.6, 1.0])
            with b_c1:
                if st.button(f"🚀 전체 소속 팀({len(team_groups)}개 팀) [{QUARTER_ROTATION_PROFILES[chosen_rot_q]['type_code']}] 5문항 일괄 출제", type="primary", use_container_width=True):
                    if not GEMINI_API_KEY:
                        st.error("Streamlit Secrets에 GOOGLE_API_KEY 또는 GEMINI_API_KEY를 설정해주세요.")
                    else:
                        cur_v = int(st.session_state.get("ccp_quiz_var_counter", 1))
                        prog_q = st.progress(0, text=f"총 {len(team_groups)}개 소속 팀의 [{chosen_rot_q}] 맞춤 CCP 평가 문제를 병렬 출제 중...")
                        new_bundles = dict(st.session_state.get("ccp_team_quiz_bundles") or {})
                        errs_q = []
                        done_q = 0
                        with ThreadPoolExecutor(max_workers=3) as q_exec:
                            fut_map = {
                                q_exec.submit(
                                    generate_single_team_ccp_quiz,
                                    tg,
                                    h_q_period,
                                    chosen_rot_q,
                                    prev_avoid_input,
                                    cur_v
                                ): tg["team_name"]
                                for tg in team_groups
                            }
                            for fut in as_completed(fut_map):
                                t_nm = fut_map[fut]
                                b_res, b_err = fut.result()
                                done_q += 1
                                if b_err:
                                    errs_q.append(b_err)
                                elif b_res:
                                    new_bundles[t_nm] = b_res
                                prog_q.progress(done_q / len(team_groups), text=f"({done_q}/{len(team_groups)}) {t_nm} 출제 완료...")
                        prog_q.empty()
                        st.session_state["ccp_team_quiz_bundles"] = new_bundles
                        st.session_state["ccp_quiz_var_counter"] = cur_v + 1
                        if errs_q:
                            st.warning("일부 팀 출제 중 오류 발생: " + " | ".join(errs_q))
                        else:
                            st.success(f"🎉 총 {len(team_groups)}개 소속 팀별 [{QUARTER_ROTATION_PROFILES[chosen_rot_q]['title_tag']}] 출제가 완료되었습니다!")

        # -----------------------------------------------------
        # [방식 2] 연간 20문항 문제은행 풀(Pool) 구축 & 무중복 5문항 즉시 추첨
        # -----------------------------------------------------
        else:
            bank_pools_state = st.session_state.get("ccp_team_bank_pools") or {}
            bk_c1, bk_c2 = st.columns([1.3, 1.1])
            with bk_c1:
                if st.button(f"🏦 1단계: 전 팀 연간 문제은행(팀당 20문항 · 총 {len(team_groups)*20}문항) 일괄 신규 구축", use_container_width=True):
                    if not GEMINI_API_KEY:
                        st.error("Streamlit Secrets에 GOOGLE_API_KEY 또는 GEMINI_API_KEY를 설정해주세요.")
                    else:
                        prog_b = st.progress(0, text=f"총 {len(team_groups)}개 팀의 연간 20문항(1~4분기 4세트 완비) 문제은행을 구축 중입니다...")
                        built_pools = dict(bank_pools_state)
                        drawn_bundles = dict(st.session_state.get("ccp_team_quiz_bundles") or {})
                        errs_b = []
                        done_b = 0
                        with ThreadPoolExecutor(max_workers=3) as b_exec:
                            fut_map = {
                                b_exec.submit(generate_team_ccp_annual_bank_pool, tg, h_q_year): tg
                                for tg in team_groups
                            }
                            for fut in as_completed(fut_map):
                                tg_obj = fut_map[fut]
                                t_nm = tg_obj["team_name"]
                                p_res, p_err = fut.result()
                                done_b += 1
                                if p_err:
                                    errs_b.append(p_err)
                                elif p_res:
                                    built_pools[t_nm] = p_res
                                    drawn_bundles[t_nm] = draw_5_quiz_from_bank_pool(
                                        p_res["pool_items"],
                                        quarter_key=h_q_quarter,
                                        team_name=t_nm,
                                        edu_period_str=h_q_period,
                                        scope_label=p_res.get("scope_label", t_nm),
                                        variation_no=1
                                    )
                                prog_b.progress(done_b / len(team_groups), text=f"({done_b}/{len(team_groups)}) {t_nm} 20문항 문제은행 구축 완료...")
                        prog_b.empty()
                        st.session_state["ccp_team_bank_pools"] = built_pools
                        st.session_state["ccp_team_quiz_bundles"] = drawn_bundles
                        st.session_state["ccp_quiz_var_counter"] = 1
                        if errs_b:
                            st.warning("일부 팀 문제은행 생성 오류: " + " | ".join(errs_b))
                        else:
                            st.success(f"🎉 전 팀 연간 문제은행(팀당 20문항) 구축 및 `{h_q_quarter}` 무중복 5문항 시험지 자동 추출이 완료되었습니다! 우측 다운로드 버튼으로 엑셀을 보관해 두세요.")

            with bk_c2:
                up_bank_xl = st.file_uploader(
                    "📂 기존에 저장해 둔 연간 문제은행 엑셀(.xlsx) 불러오기 (AI 호출 없이 즉시 복원):",
                    type=["xlsx"],
                    key="ccp_bank_xl_loader"
                )
                if up_bank_xl is not None:
                    b_sig = f"{up_bank_xl.name}_{up_bank_xl.size}"
                    if st.session_state.get("last_bank_xl_sig") != b_sig:
                        try:
                            restored_pools = load_ccp_bank_pools_from_excel(up_bank_xl)
                            if restored_pools:
                                st.session_state["ccp_team_bank_pools"] = restored_pools
                                st.session_state["last_bank_xl_sig"] = b_sig
                                auto_drawn = {}
                                for tg in team_groups:
                                    tn = tg["team_name"]
                                    if tn in restored_pools:
                                        auto_drawn[tn] = draw_5_quiz_from_bank_pool(
                                            restored_pools[tn]["pool_items"],
                                            quarter_key=h_q_quarter,
                                            team_name=tn,
                                            edu_period_str=h_q_period,
                                            scope_label=", ".join(tg["sub_items"]),
                                            variation_no=1
                                        )
                                st.session_state["ccp_team_quiz_bundles"] = auto_drawn
                                st.success(f"✅ 문제은행 복원 완료! ({len(restored_pools)}개 팀 풀 로드 및 `{h_q_quarter}` 5문항 자동 세팅됨)")
                        except Exception as b_ex:
                            st.error(f"문제은행 엑셀 복원 오류: {b_ex}")

            bank_pools_state = st.session_state.get("ccp_team_bank_pools") or {}
            ready_pool_teams = [tg["team_name"] for tg in team_groups if tg["team_name"] in bank_pools_state]
            if ready_pool_teams:
                dr_c1, dr_c2, dr_c3 = st.columns([1.1, 1.1, 1.1])
                with dr_c1:
                    draw_q_sel = st.selectbox("문제은행에서 추출할 분기 세트:", q_list, index=default_rot_idx, key="bank_draw_q")
                with dr_c2:
                    if st.button(f"🎯 `{draw_q_sel}` 권장 무중복 5문항 정석 추출 (0.1초)", type="primary", use_container_width=True):
                        drawn_now = dict(st.session_state.get("ccp_team_quiz_bundles") or {})
                        for tg in team_groups:
                            tn = tg["team_name"]
                            if tn in bank_pools_state:
                                drawn_now[tn] = draw_5_quiz_from_bank_pool(
                                    bank_pools_state[tn]["pool_items"],
                                    quarter_key=draw_q_sel,
                                    team_name=tn,
                                    edu_period_str=f"{h_q_year}년 {draw_q_sel}",
                                    scope_label=", ".join(tg["sub_items"]),
                                    variation_no=1
                                )
                        st.session_state["ccp_team_quiz_bundles"] = drawn_now
                        st.session_state["ccp_quiz_var_counter"] = 1
                        st.success(f"✅ 연간 문제은행에서 `{draw_q_sel}` 전용 5문항(타 분기와 중복 0%)을 추출했습니다!")
                with dr_c3:
                    if st.button("🎲 문제은행 내 새로운 랜덤 5문항 조합 재추첨", use_container_width=True):
                        nxt_v = int(st.session_state.get("ccp_quiz_var_counter", 1)) + 1
                        drawn_now = dict(st.session_state.get("ccp_team_quiz_bundles") or {})
                        for tg in team_groups:
                            tn = tg["team_name"]
                            if tn in bank_pools_state:
                                drawn_now[tn] = draw_5_quiz_from_bank_pool(
                                    bank_pools_state[tn]["pool_items"],
                                    quarter_key=draw_q_sel,
                                    team_name=tn,
                                    edu_period_str=f"{h_q_year}년 {draw_q_sel}",
                                    scope_label=", ".join(tg["sub_items"]),
                                    variation_no=nxt_v
                                )
                        st.session_state["ccp_team_quiz_bundles"] = drawn_now
                        st.session_state["ccp_quiz_var_counter"] = nxt_v
                        st.success(f"🎲 20문항 풀 내부에서 새로운 5문항 조합(#{nxt_v})과 새 정답 번호 배치로 재추첨했습니다!")

        # -----------------------------------------------------
        # 공통 다운로드 바 (이번 분기 5문항 팀별 시트 + 연간 20문항 문제은행 마스터 시트 통합)
        # -----------------------------------------------------
        ccp_bundles_now = st.session_state.get("ccp_team_quiz_bundles") or {}
        bank_pools_now = st.session_state.get("ccp_team_bank_pools") or {}
        ordered_ready_bundles = {
            tg["team_name"]: ccp_bundles_now[tg["team_name"]]
            for tg in team_groups
            if tg["team_name"] in ccp_bundles_now
        }

        if ordered_ready_bundles:
            st.markdown("---")
            dl_b1, dl_b2 = st.columns(2)
            with dl_b1:
                xl_all_teams = export_quiz_bundles_to_excel_bytes(
                    ordered_ready_bundles,
                    f"연세유업 {h_q_period} 팀별 CCP 검증 평가",
                    bank_pools_dict=bank_pools_now if bank_pools_now else None
                )
                q_ext = "xlsx" if OPENPYXL_AVAILABLE else "csv"
                bank_tag_lbl = " + 연간20문항풀 시트 포함" if bank_pools_now else ""
                st.download_button(
                    label=f"📥 전 팀 CCP 평가 엑셀(.{q_ext} · 팀별 시트 분리{bank_tag_lbl}) 다운로드",
                    data=xl_all_teams,
                    file_name=f"연세유업_{h_q_year}년_{h_q_quarter}_팀별_CCP평가문제_통합.{q_ext}",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if OPENPYXL_AVAILABLE else "text/csv",
                    use_container_width=True
                )
            with dl_b2:
                all_txt_joined = ("\n\n" + ("=" * 65) + "\n\n").join(
                    [b["combined_text"] for b in ordered_ready_bundles.values()]
                )
                st.download_button(
                    label="📥 전 팀 이번 분기 5문항 문제지 + 정답·해설 통합 텍스트(.txt) 다운로드",
                    data=all_txt_joined.encode("utf-8-sig"),
                    file_name=f"연세유업_{h_q_year}년_{h_q_quarter}_팀별_CCP평가문제_통합.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        st.markdown("---")
        team_subtabs = st.tabs([f"🏭 {tg['team_name']}" for tg in team_groups])
        for idx_t, tg in enumerate(team_groups):
            t_name = tg["team_name"]
            with team_subtabs[idx_t]:
                top_c1, top_c2 = st.columns([2.1, 1.1])
                with top_c1:
                    pool_cnt_info = len(bank_pools_now[t_name]["pool_items"]) if t_name in bank_pools_now else 0
                    pool_badge = f" · 🏦 문제은행 {pool_cnt_info}문항 보유 중" if pool_cnt_info else ""
                    st.markdown(f"**대상 품목·공정 범위:** `{', '.join(tg['sub_items'])}` (총 {len(tg['rows_df'])}개 CCP{pool_badge})")
                with top_c2:
                    if "방식 1" in ccp_quiz_mode:
                        if st.button(f"🔄 {t_name} 다른 각도·조합으로 개별 재출제", key=f"regen_team_q_{idx_t}", use_container_width=True):
                            if not GEMINI_API_KEY:
                                st.error("API 키를 확인해주세요.")
                            else:
                                nxt_v = int(st.session_state.get("ccp_quiz_var_counter", 1)) + 1
                                rot_q_cur = st.session_state.get("ccp_rot_lens_sel", h_q_quarter)
                                prev_av_cur = st.session_state.get("ccp_prev_avoid_txt", "")
                                prev_self = (st.session_state.get("ccp_team_quiz_bundles") or {}).get(t_name, {}).get("questions_text", "")
                                combined_avoid = f"{prev_av_cur}\n{prev_self}".strip()
                                with st.spinner(f"{t_name} 전용 CCP 평가 문제를 직전 문항과 겹치지 않게 새로 출제 중..."):
                                    one_res, one_err = generate_single_team_ccp_quiz(
                                        tg, h_q_period, rot_q_cur, combined_avoid, nxt_v
                                    )
                                if one_err:
                                    st.error(one_err)
                                elif one_res:
                                    st.session_state["ccp_team_quiz_bundles"][t_name] = one_res
                                    st.session_state["ccp_quiz_var_counter"] = nxt_v
                                    st.rerun()
                    else:
                        if st.button(f"🏦 {t_name} 20문항 문제은행 개별 구축 / 갱신", key=f"regen_bank_q_{idx_t}", use_container_width=True):
                            if not GEMINI_API_KEY:
                                st.error("API 키를 확인해주세요.")
                            else:
                                with st.spinner(f"{t_name} 연간 20문항 문제은행을 구축하고 있습니다..."):
                                    p_res, p_err = generate_team_ccp_annual_bank_pool(tg, h_q_year)
                                if p_err:
                                    st.error(p_err)
                                elif p_res:
                                    if "ccp_team_bank_pools" not in st.session_state or st.session_state["ccp_team_bank_pools"] is None:
                                        st.session_state["ccp_team_bank_pools"] = {}
                                    st.session_state["ccp_team_bank_pools"][t_name] = p_res
                                    dq_cur = st.session_state.get("bank_draw_q", h_q_quarter)
                                    st.session_state["ccp_team_quiz_bundles"][t_name] = draw_5_quiz_from_bank_pool(
                                        p_res["pool_items"],
                                        quarter_key=dq_cur,
                                        team_name=t_name,
                                        edu_period_str=f"{h_q_year}년 {dq_cur}",
                                        scope_label=", ".join(tg["sub_items"]),
                                        variation_no=1
                                    )
                                    st.rerun()

                t_bundle = (st.session_state.get("ccp_team_quiz_bundles") or {}).get(t_name)
                if not t_bundle:
                    st.caption(f"아직 `{t_name}` 시험지가 생성되지 않았습니다. 상단 일괄 출제 또는 우측 개별 버튼을 눌러주세요.")
                else:
                    if t_bundle.get("rotation_tag"):
                        st.caption(f"🎯 적용된 출제 기준: **{t_bundle['rotation_tag']}**")
                    qc_l, qc_r = st.columns(2)
                    with qc_l:
                        st.markdown(f"#### 📋 [{t_name}] 담당자 배포용 문제지 (5문항)")
                        st.code(t_bundle["questions_text"], language="text")
                    with qc_r:
                        st.markdown(f"#### ✅ [{t_name}] 정답 및 상세 해설")
                        st.code(t_bundle["answers_text"], language="text")

                if t_name in bank_pools_now:
                    with st.expander(f"🏦 [{t_name}] 보유 중인 연간 20문항 문제은행 전체 목록 확인"):
                        pool_rows_disp = []
                        for p_it in bank_pools_now[t_name]["pool_items"]:
                            pool_rows_disp.append({
                                "번호": p_it["question_no"],
                                "권장 분기": p_it.get("quarter_slot", ""),
                                "난이도": p_it.get("difficulty", ""),
                                "질문": p_it["question"],
                                "정답": "(1) O" if p_it.get("q_type") == "OX" else f"({p_it['answer_num']})"
                            })
                        st.dataframe(pd.DataFrame(pool_rows_disp), use_container_width=True, hide_index=True)
# ==========================================
# [12] 메인 애플리케이션 UI (좌측 사이드바: 월간 위생교육 ↔ 분기 HACCP 교육 모드 전환 + 4번 하이브리드 평가 문제 탭)
# ==========================================
def main():
    st.markdown(custom_theme_css, unsafe_allow_html=True)

    for key in [
        "slides_data", "pre_calc_log", "final_video_bytes", "final_pptx_bytes",
        "custom_font_paths", "leader_photos", "intro_full_slide_bytes",
        "intro_extracted_raw_text", "last_intro_file_sig",
        "ccp_master_df", "last_ccp_excel_sig", "active_edu_meta",
        "hygiene_quiz_bundle", "ccp_team_quiz_bundles",
        "ccp_team_bank_pools", "ccp_quiz_var_counter", "last_bank_xl_sig"
    ]:
        if key not in st.session_state:
            if key in ("custom_font_paths", "ccp_team_quiz_bundles", "ccp_team_bank_pools"):
                st.session_state[key] = {}
            elif key == "ccp_quiz_var_counter":
                st.session_state[key] = 1
            elif key == "leader_photos":
                st.session_state[key] = load_default_leader_photos_from_repo()
            elif key == "ccp_master_df":
                st.session_state[key] = get_default_ccp_master_df()
            elif key == "active_edu_meta":
                today_init = datetime.date.today()
                st.session_state[key] = {
                    "year": int(today_init.year),
                    "month": int(today_init.month),
                    "month_str": f"{today_init.month}월",
                    "period_str": f"{today_init.year}년 {today_init.month}월",
                    "ym_footer": f"{today_init.year}년 {today_init.month:02d}월",
                    "file_tag": f"{today_init.year}년_{today_init.month}월_위생교육",
                    "topic": "작업장 이물혼입 예방 및 영업장 위생관리"
                }
            else:
                st.session_state[key] = None

    # --- 좌측 사이드바 ---
    with st.sidebar:
        st.header("🧭 교육 과정 모드 선택")
        course_mode = st.radio(
            "제작할 교육 과정을 선택하세요:",
            [
                "🧼 월간 정기 위생교육",
                "🛡️ 분기별 HACCP·CCP 정기교육"
            ],
            index=0,
            help="월간 위생교육(당부말씀·본론·이벤트·월간 평가문제)과 분기별 HACCP 교육(PART 1 이론 + PART 2 팀별 CCP 엑셀 연동 + 분기 로테이션/문제은행 평가문제)을 전환합니다."
        )
        is_haccp_mode = ("HACCP" in course_mode)

        st.markdown("---")
        st.header("🧠 유료 AI 엔진 직결 상태")
        key_type_label = "Gemini Paid API (학습 차단 적용)"
        st.info(f"• **연결 방식:** `{key_type_label}`\n• **기획·대본·출제:** `{PLANNING_MODEL}`\n• **3D 맞춤 도면:** `{VISUAL_OMNI_MODEL}`")

        st.markdown("---")
        st.header("🎙️ 남녀 2인 대담 & 중저음 남성 성우 설정")
        tts_engine = st.radio(
            "음성 합성 엔진 선택 (하이톤 남성 Puck 제외 · 남녀 2인 대담 중심)",
            [
                "Gemini Native TTS (NotebookLM 동일 계열 · 남녀 2인 대담 추천)",
                "Edge Neural TTS (보조 중저음 남성 신경망 성우)",
                "OpenAI TTS (ChatGPT 중저음 남성 성우)"
            ],
            index=0
        )

        gemini_voice = "Charon"
        gemini_partner_voice = "Aoede"
        gemini_dialogue = True
        openai_model = "gpt-4o-mini-tts"
        openai_voice = "onyx"
        edge_voice = "ko-KR-HyunsuMultilingualNeural"
        edge_pitch = "+0Hz"
        openai_key_input = DEFAULT_OPENAI_KEY

        if "Gemini" in tts_engine:
            gemini_voice_map = {
                "🎙️ 남녀 2인 정석 대담 (중저음 남성 Charon + 차분한 여성 Aoede - 기본 추천)": ("Charon", "Aoede", True, "ko-KR-HyunsuMultilingualNeural"),
                "🎙️ 남녀 2인 명쾌 대담 (중저음 남성 Charon + 또렷한 여성 Kore - 수치 전달 우수)": ("Charon", "Kore", True, "ko-KR-HyunsuMultilingualNeural"),
                "🎙️ 남녀 2인 아나운서 대담 (단정한 남성 Orus + 차분한 여성 Aoede)": ("Orus", "Aoede", True, "ko-KR-InJoonNeural"),
                "🎙️ 남녀 2인 현장 강조 대담 (힘 있는 남성 Fenrir + 안정감 여성 Leda)": ("Fenrir", "Leda", True, "ko-KR-InJoonNeural"),
                "🎙️ 남성 2인 대담 (중저음 남성 Charon + 단정한 남성 파트너 Orus)": ("Charon", "Orus", True, "ko-KR-HyunsuMultilingualNeural"),
                "Charon 단독 (신뢰감 있고 차분한 중저음 남성 강사 - 1인 추천)": ("Charon", "Aoede", False, "ko-KR-HyunsuMultilingualNeural"),
                "Orus 단독 (단정하고 안정감 있는 남성 아나운서톤)": ("Orus", "Aoede", False, "ko-KR-InJoonNeural"),
                "Fenrir 단독 (힘 있고 명확한 현장 브리핑 남성 강사)": ("Fenrir", "Aoede", False, "ko-KR-InJoonNeural")
            }
            chosen_g_label = st.selectbox("2인 남녀 대담 / 중저음 남성 보이스 조합 선택", list(gemini_voice_map.keys()), index=0)
            gemini_voice, gemini_partner_voice, gemini_dialogue, edge_voice = gemini_voice_map[chosen_g_label]
        elif "OpenAI" in tts_engine:
            openai_key_input = st.text_input("OpenAI API Key", value=DEFAULT_OPENAI_KEY, type="password").strip().strip('"').strip("'")
            gemini_dialogue = False
            openai_model = st.selectbox("OpenAI 음성 모델", ["gpt-4o-mini-tts", "tts-1-hd"], index=0)
            openai_voice_map = {
                "onyx (무게감 있는 중저음 남성 강사 - 기본 추천)": ("onyx", "ko-KR-HyunsuMultilingualNeural", "-3Hz"),
                "echo (차분하고 안정감 있는 남성 강사)": ("echo", "ko-KR-InJoonNeural", "+0Hz"),
                "verse (단정하고 또렷한 남성 내레이션)": ("verse", "ko-KR-InJoonNeural", "+0Hz")
            }
            chosen_v_label = st.selectbox("ChatGPT 중저음 남성 보이스 선택", list(openai_voice_map.keys()), index=0)
            openai_voice, edge_voice, edge_pitch = openai_voice_map[chosen_v_label]
        else:
            gemini_dialogue = False
            edge_voice_map = {
                "현수 (중후하고 차분한 남성 강사 - 기본 추천)": ("ko-KR-HyunsuMultilingualNeural", "+0Hz"),
                "현수 딥톤 (무게감 있는 중저음 남성 브리핑)": ("ko-KR-HyunsuMultilingualNeural", "-4Hz"),
                "인준 (단정하고 또렷한 남성 아나운서)": ("ko-KR-InJoonNeural", "+0Hz"),
                "인준 차분톤 (안정감 있는 중저음 현장 강사)": ("ko-KR-InJoonNeural", "-4Hz")
            }
            chosen_e_label = st.selectbox("중저음 남성 신경망 성우 선택", list(edge_voice_map.keys()), index=0)
            edge_voice, edge_pitch = edge_voice_map[chosen_e_label]

        voice_speed = st.slider("말하기 속도 배율 (자연스러운 정속 1.00 권장)", min_value=0.92, max_value=1.16, value=1.00, step=0.02)

        tts_config = {
            "engine": tts_engine,
            "gemini_key": GEMINI_API_KEY,
            "gemini_voice": gemini_voice,
            "gemini_partner_voice": gemini_partner_voice,
            "gemini_dialogue": gemini_dialogue,
            "openai_key": openai_key_input,
            "openai_model": openai_model,
            "openai_voice": openai_voice,
            "edge_voice": edge_voice,
            "edge_pitch": edge_pitch,
            "speed": voice_speed
        }

        if st.button("🔊 선택한 2인 남녀 대담 / 성우 오프닝 미리듣기", use_container_width=True):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_aud:
                sample_path = tmp_aud.name
            edu_sample_word = "분기별 정기 HACCP 및 CCP 모니터링 교육" if is_haccp_mode else "월간 정기 위생교육"
            sample_txt = (
                f"진행자: {MANDATORY_OPENING_LINE} 오늘 {edu_sample_word}도 현장에서 꼭 필요한 핵심만 귀에 쏙쏙 들어오게 함께 살펴보겠습니다.\n"
                "파트너: 네, 반갑습니다! 작업 현장에서 바로 실천할 수 있는 핵심 기준들을 질문과 대화로 알기 쉽게 짚어드리겠습니다."
                if gemini_dialogue else
                f"{MANDATORY_OPENING_LINE} 연세유업 아산공장 임직원 여러분, 이번 {edu_sample_word}을 차분하고 명확하게 시작해 보겠습니다."
            )
            with st.spinner("실제 성우 오디오 샘플을 합성하고 있습니다..."):
                _, tts_meta = create_natural_tts_audio(sample_txt, sample_path, tts_config, return_meta=True)
            with open(sample_path, "rb") as af:
                st.audio(af.read(), format="audio/mp3")
            st.caption(f"🎙️ 출력 확인: `{tts_meta.get('used_engine', '')}`")
            if tts_meta.get("warning"):
                st.warning(tts_meta["warning"])
            if os.path.exists(sample_path):
                try:
                    os.remove(sample_path)
                except Exception:
                    pass
        st.header("🎨 슬라이드 테마 설정")
        theme_mode = st.radio(
            "슬라이드 디자인 테마",
            ["10월 스타일 (라이트 블루프린트 모눈 테마)", "9월 스타일 (다크 사이버네틱 네온 테마)"],
            index=0
        )

        st.markdown("---")
        st.header("🔤 깃허브 font/ 폴더 서체 연동")
        FONT_OPTIONS = ["연세제목체", "연세본문체", "맑은고딕"]
        selected_title_font = st.selectbox("제목 글씨체", FONT_OPTIONS, index=0)
        selected_body_font = st.selectbox("본문 글씨체", FONT_OPTIONS, index=1)

        t_found = find_font_file(selected_title_font, is_bold=True, custom_font_paths=st.session_state["custom_font_paths"])
        b_found = find_font_file(selected_body_font, is_bold=False, custom_font_paths=st.session_state["custom_font_paths"])
        st.caption(f"✅ 제목 로드됨: `{t_found if t_found else '기본 폰트'}`")
        st.caption(f"✅ 본문 로드됨: `{b_found if b_found else '기본 폰트'}`")

        with st.expander("📁 임시 폰트 파일 수동 업로드 (비상용)"):
            for f_label, k_id in [("연세제목체", "u_yt"), ("연세본문체", "u_yb"), ("맑은고딕", "u_mg")]:
                f_obj = st.file_uploader(f_label, type=["ttf", "otf"], key=k_id)
                if f_obj:
                    ext = os.path.splitext(f_obj.name)[1]
                    p = os.path.join(tempfile.gettempdir(), f"font_{f_label}{ext}")
                    with open(p, "wb") as wf:
                        wf.write(f_obj.getbuffer())
                    st.session_state["custom_font_paths"][f_label] = p

        font_config = {
            "title_font": selected_title_font,
            "body_font": selected_body_font,
            "custom_paths": st.session_state["custom_font_paths"]
        }

    # --- 상단 헤더 배너 ---
    if is_haccp_mode:
        st.markdown("<h1>🛡️ 연세유업 AI 분기 HACCP·CCP 교육 스튜디오 <span style='font-size:0.45em; color:#0369a1;'>(PART 1 이론 · PART 2 엑셀 직결 · 분기 로테이션/문제은행 출제)</span></h1>", unsafe_allow_html=True)
        st.markdown("**PART 1 분기별 맞춤 HACCP 이론**, **PART 2 팀·품목별 CCP 모니터링 6열 마스터 표**, 그리고 **소속 팀별 CCP 하이브리드 평가 문제(분기 각도 로테이션 & 20문항 문제은행)**까지 원스톱으로 완성합니다.")
    else:
        st.markdown("<h1>🧼 연세유업 AI 월간 위생교육 스튜디오 <span style='font-size:0.45em; color:#64748b;'>(중저음 남성 고정 · 통일형 스마트 폰트 · 5문항 자동 출제)</span></h1>", unsafe_allow_html=True)
        st.markdown(f"유료 Gemini API 단일 연결로 **`{MANDATORY_OPENING_LINE}` 중저음 남성 오프닝 고정**, **잘림 0% 슬라이드**, **10~15분 대본**, **10·11월 기출 수준 5문항 평가 문제**를 원클릭 제작합니다.")
    st.markdown("<hr>", unsafe_allow_html=True)

    tab1_title = (
        "1. 분기 HACCP 설정 (PART 1 이론 & PART 2 팀별 CCP 엑셀)"
        if is_haccp_mode else
        "1. 교육 연도·월·목표 시간(10~15분) & 당부말씀 설정"
    )
    tab4_title = (
        "4. 소속 팀별 CCP 하이브리드 평가 문제 (로테이션 & 문제은행)"
        if is_haccp_mode else
        "4. 월간 위생교육 평가 문제(5문항) 자동 출제"
    )
    tab1, tab2, tab3, tab4 = st.tabs([
        tab1_title,
        "2. 고해상도 슬라이드 미리보기 & 대본·표·도면 편집",
        "3. 고해상도 이미지 PPTX & 중저음 성우 MP4 렌더링",
        tab4_title
    ])

    today_dt = datetime.date.today()

    # ==========================================
    # 탭 1: 좌측 사이드바 모드에 따라 전용 단계로 자동 전환
    # ==========================================
    with tab1:
        # ---------------------------------------------------------
        # [모드 A] 🧼 월간 정기 위생교육
        # ---------------------------------------------------------
        if not is_haccp_mode:
            col_m0, col_m1, col_m2, col_m3 = st.columns([0.9, 0.8, 2.0, 1.3])
            with col_m0:
                edu_year_num = st.number_input("교육 기준 연도:", min_value=2024, max_value=2035, value=int(today_dt.year), step=1, key="hyg_year")
            with col_m1:
                edu_month_num = st.number_input("교육 기준 월:", min_value=1, max_value=12, value=int(today_dt.month), step=1, key="hyg_month")
                edu_month_str = f"{edu_month_num}월"
                edu_ym_full_str = f"{edu_year_num}년 {edu_month_str}"
            with col_m2:
                topic = st.text_input("이번 달 위생교육 핵심 주제:", value="작업장 이물혼입 예방 및 영업장 위생관리", key="hyg_topic")
            with col_m3:
                target_video_mins = st.slider(
                    "⏱️ 목표 교육 영상 시간 (분):",
                    min_value=4,
                    max_value=18,
                    value=12,
                    step=1,
                    key="hyg_mins",
                    help="말속도를 늦추지 않고 대본 분량을 심층 확장하여 연간 2시간(월 10~15분) 기준을 충족합니다."
                )

            st.markdown("### 🎥 Step 1. 참고할 원본 교육 영상(MP4) 또는 교육 자료 업로드")
            workflow_mode = st.radio(
                "본론 슬라이드 생성 방식:",
                [
                    "표준 모드: 참고 교육 영상(MP4)·문서(PPTX/PDF) 분석 ➡️ 3D 맞춤 도면 & 10~15분 대화형/강의형 대본 자동 제작",
                    "PDF 직행 모드: 이미 완성된 슬라이드 PDF 업로드 ➡️ 원본 디자인 유지 + 당부말씀·이벤트 결합 및 목표 시간 맞춤 더빙"
                ],
                index=0,
                key="hyg_wf"
            )

            uploaded_sources = []
            extra_source_text = ""
            existing_pdf_file = None
            body_slide_count = 12

            if "표준 모드" in workflow_mode:
                col_s1, col_s2 = st.columns([1.2, 1])
                with col_s1:
                    uploaded_sources = st.file_uploader(
                        "참고할 원본 교육 영상(MP4) 또는 문서(PDF, PPTX) 업로드 (복수 선택 가능):",
                        type=["mp4", "pdf", "pptx"],
                        accept_multiple_files=True,
                        key="hyg_up_src"
                    )
                    body_slide_count = st.slider(
                        "본론 슬라이드 생성 장수 (10~15분 영상은 11~15장 권장 / 당부말씀·표지·목차·이벤트 제외):",
                        min_value=4,
                        max_value=18,
                        value=12,
                        key="hyg_body_cnt"
                    )
                with col_s2:
                    extra_source_text = st.text_area(
                        "추가 반영할 사내 수칙 / 한계기준 수치 (선택):",
                        height=135,
                        placeholder="예: 검사구역 조도 540 Lux 이상, 금속 이물 2mm 이상 검출 불가, 자석봉 오전/오후 1회 이상 세척 등",
                        key="hyg_extra_txt"
                    )
            else:
                existing_pdf_file = st.file_uploader("완성된 교육 자료 PDF 파일 업로드:", type=["pdf"], key="hyg_pdf_only")

            st.markdown("---")

            st.markdown("### 👔 Step 2. 오프닝: 월간 위생교육 전 당부말씀 (Auto-Fit 글씨 자동 조절 & PDF 원본 그대로 사용 지원)")
            intro_mode = st.radio(
                "당부 말씀 적용 방식:",
                [
                    "PPTX 업로드 또는 텍스트 입력 (부문장님 얼굴 사진 깃허브 고정 + 글자 잘림 없는 Auto-Fit 표준 레이아웃)",
                    "당부 말씀 슬라이드 완성본 이미지/PDF 통째로 올리기 (원본 슬라이드 그림 100% 그대로 표시 + PDF 텍스트 자동 대본 연동)",
                    "당부 말씀 슬라이드 생략"
                ],
                key="hyg_intro_mode"
            )

            intro_custom_text = ""
            ldr_prod = ldr_dairy = ldr_ambient = ldr_qc = ""

            if "PPTX 업로드" in intro_mode:
                st.session_state["intro_full_slide_bytes"] = None
                if not st.session_state.get("leader_photos"):
                    st.session_state["leader_photos"] = load_default_leader_photos_from_repo()

                leader_pptx = st.file_uploader("📄 '위생교육 전 말씀.pptx' 업로드 (4분 말씀 텍스트만 자동 추출 / 길어도 글씨 크기 자동 맞춤):", type=["pptx"], key="ldr_pptx")
                parsed_leaders = {}
                if leader_pptx:
                    parsed_leaders = parse_leader_pptx_text_only(leader_pptx)
                    st.success("PPTX에서 4분의 당부 말씀 텍스트를 추출했습니다! (말씀이 길어도 카드 크기에 맞춰 글씨가 자동 축소됩니다)")

                default_prod = parsed_leaders.get("생산본부") or "일교차가 커지면서 외부 해충이나 이물질이 따뜻한 실내 작업장으로 유입되기 쉬워 각별한 주의가 필요한 시기입니다. 우리 연세유업 아산공장의 흔들림 없는 식품 안전은 결국 현장에 계신 여러분의 빈틈없는 이물 관리와 밀폐 수칙 준수에서 시작됩니다. 현장에 정착된 철저한 HACCP 실행력을 바탕으로 위해요소를 사전에 100% 차단하는 든든한 방어선 역할을 해 주시길 당부 드립니다."
                default_dairy = parsed_leaders.get("유제품생산부문") or "유제품은 미생물과 주변 환경변화에 매우 민감한 특성을 가지고 있습니다. 공장 천정, 덕트, 배관 표면 등에 결로가 발생하면 곰팡이 증식 조건이 되므로 작업장 환경 청소와 철저한 건조 관리에 많은 관심이 필요합니다. 일일 건강 모니터링도 철저히 실천해 주시기 바랍니다."
                default_ambient = parsed_leaders.get("상온제품생산부문") or "상온제품의 안전성을 책임지는 핵심은 멸균 온도 관리와 여과망 점검 등 철저한 CCP 모니터링에 있습니다. 각 공정의 한계기준을 명확히 숙지하고 이탈 시 즉각적인 조치가 이루어질 수 있도록 만전을 기해 주십시오. 완벽한 CCP 점검과 작업장 밀폐를 당부드립니다."
                default_qc = parsed_leaders.get("품질안전부문") or "식품 제조에 있어 '이물 혼입'은 우리가 쌓아온 고객의 신뢰를 한순간에 무너뜨리는 가장 치명적인 사고입니다. 품질과 안전에는 어떠한 타협도 있을 수 없음을 명심하고, 철저한 밀폐와 꼼꼼한 개인위생 등 기본에 충실한 원칙 중심의 현장관리를 실천해 주실 것을 당부드립니다."

                ldr_prod = st.text_area("🔴 [상단 와이드] 생산본부 (생산본부장)", value=default_prod, height=85)
                col_b1, col_b2, col_b3 = st.columns(3)
                with col_b1:
                    ldr_dairy = st.text_area("🔵 [하단 좌측] 유제품생산부문 (유제품생산부문장)", value=default_dairy, height=135)
                with col_b2:
                    ldr_ambient = st.text_area("🔵 [하단 중앙] 상온제품생산부문 (상온제품생산부문장)", value=default_ambient, height=135)
                with col_b3:
                    ldr_qc = st.text_area("🔵 [하단 우측] 품질안전부문 (품질안전부문장)", value=default_qc, height=135)

                with st.expander("📸 부문장님 프로필 사진 개별 확인 / 수동 교체 (선택)"):
                    p_cols = st.columns(4)
                    for idx_p, (dept_k, label_k) in enumerate([
                        ("생산본부", "생산본부장 사진"),
                        ("유제품생산부문", "유제품생산부문장 사진"),
                        ("상온제품생산부문", "상온제품생산부문장 사진"),
                        ("품질안전부문", "품질안전부문장 사진")
                    ]):
                        with p_cols[idx_p]:
                            up_p = st.file_uploader(label_k, type=["png", "jpg", "jpeg"], key=f"lp_{dept_k}")
                            if up_p:
                                st.session_state["leader_photos"][dept_k] = up_p.getvalue()
                            if st.session_state["leader_photos"].get(dept_k):
                                st.image(st.session_state["leader_photos"][dept_k], width=90, caption=f"{label_k} 적용됨")

                intro_custom_text = (
                    f"[생산본부장]: {ldr_prod}\n"
                    f"[유제품생산부문장]: {ldr_dairy}\n"
                    f"[상온제품생산부문장]: {ldr_ambient}\n"
                    f"[품질안전부문장]: {ldr_qc}"
                )

            elif "통째로 올리기" in intro_mode:
                col_fs1, col_fs2 = st.columns([1, 1])
                with col_fs1:
                    intro_slide_file = st.file_uploader("당부 말씀 슬라이드 이미지(PNG/JPG) 또는 1페이지 PDF 업로드:", type=["png", "jpg", "jpeg", "pdf"], key="intro_raw_slide")
                    if intro_slide_file:
                        ext_i = os.path.splitext(intro_slide_file.name)[1].lower()
                        file_sig = f"{intro_slide_file.name}_{intro_slide_file.size}"
                        if ext_i == ".pdf" and PYMUPDF_AVAILABLE:
                            p_list = extract_pages_from_pdf(intro_slide_file.getvalue())
                            if p_list:
                                st.session_state["intro_full_slide_bytes"] = p_list[0]["image_bytes"]
                                if st.session_state.get("last_intro_file_sig") != file_sig:
                                    st.session_state["intro_extracted_raw_text"] = p_list[0]["text"]
                                    st.session_state["last_intro_file_sig"] = file_sig
                                st.success("PDF 슬라이드 화면을 100% 원본 그대로 고정했으며, 내부 말씀 텍스트를 우측 대본창에 자동 추출했습니다!")
                        else:
                            st.session_state["intro_full_slide_bytes"] = intro_slide_file.getvalue()
                            st.session_state["last_intro_file_sig"] = file_sig
                            st.success("업로드하신 당부 말씀 이미지를 100% 원본 그대로 사용합니다.")
                with col_fs2:
                    default_raw_intro = st.session_state.get("intro_extracted_raw_text") or "생산본부장님 및 유제품, 상온, 품질안전 각 부문장님께서 철저한 이물 관리와 기본 위생 수칙 준수를 당부하셨습니다."
                    intro_custom_text = st.text_area(
                        "성우가 읽을 당부 말씀 원문 (PDF 업로드 시 자동 채움):",
                        value=default_raw_intro,
                        height=145
                    )

            st.markdown("---")

            st.markdown(f"### 🎁 Step 3. 클로징: {edu_ym_full_str} 위생교육 이벤트 안내 (월별 순번 자동 계산 고정 양식)")
            include_outro = st.checkbox("마지막 슬라이드에 고정 양식 이벤트 페이지 자동 추가", value=True, key="hyg_outro_chk")
            if include_outro:
                default_r1 = int(edu_month_num)
                default_r2 = int(edu_month_num) + 30
                default_r3 = int(edu_month_num) + 60
                col_ev1, col_ev2, col_ev3, col_ev4 = st.columns([1, 1, 1, 1.5])
                with col_ev1:
                    ev_rank1 = st.number_input("당첨 순번 1", min_value=1, max_value=500, value=default_r1, step=1)
                with col_ev2:
                    ev_rank2 = st.number_input("당첨 순번 2", min_value=1, max_value=500, value=default_r2, step=1)
                with col_ev3:
                    ev_rank3 = st.number_input("당첨 순번 3", min_value=1, max_value=500, value=default_r3, step=1)
                with col_ev4:
                    ev_prize_amount = st.text_input("경품 강조 금액 (붉은색)", value="10,000원")

            st.markdown("<br>", unsafe_allow_html=True)

            mode_btn_label = "NotebookLM 2인 남성 대담" if gemini_dialogue else "중저음 남성 강사 구어체"
            if st.button(f"🚀 {edu_ym_full_str} 위생교육 · 목표 {target_video_mins}분 [{mode_btn_label}] 대본 & Auto-Fit 슬라이드 생성 시작", type="primary", use_container_width=True):
                if not GEMINI_API_KEY:
                    st.error("Streamlit Secrets에 GOOGLE_API_KEY 또는 GEMINI_API_KEY를 설정해주세요.")
                elif "표준 모드" in workflow_mode:
                    with st.spinner(f"1/2단계: [{PLANNING_MODEL}] {edu_ym_full_str} 슬라이드 기획 및 [{mode_btn_label}] 초안 설계 중..."):
                        gemini_files = []
                        combined_text = extra_source_text

                        for f in uploaded_sources:
                            ext = os.path.splitext(f.name)[1].lower()
                            if ext == ".pptx":
                                p_txt, _ = extract_text_and_Media_from_pptx(f)
                                combined_text += f"\n\n[참고 PPTX ({f.name}) 내용]:\n{p_txt}"
                            elif ext == ".pdf" and PYMUPDF_AVAILABLE:
                                pdf_pages = extract_pages_from_pdf(f.getvalue())
                                pdf_txt = "\n\n".join([f"[페이지 {p['page_num']}]\n{p['text']}" for p in pdf_pages if p.get("text")])
                                combined_text += f"\n\n[참고 PDF ({f.name}) 내용]:\n{pdf_txt}"
                            elif ext == ".mp4":
                                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                                    tmp.write(f.getbuffer())
                                    tmp_path = tmp.name
                                try:
                                    gemini_files.append(build_inline_video_part(tmp_path))
                                finally:
                                    if os.path.exists(tmp_path):
                                        os.remove(tmp_path)
                            else:
                                gemini_files.append(types.Part.from_bytes(data=f.getvalue(), mime_type="application/pdf"))

                        intro_cfg = {"mode": intro_mode, "custom_text": intro_custom_text}
                        slides, pre_log, err = generate_ai_storyboard(
                            topic, edu_year_num, edu_month_str, body_slide_count, intro_cfg, gemini_files, combined_text, dialogue_mode=gemini_dialogue
                        )

                    if err:
                        st.error(err)
                    else:
                        slides = [s for s in slides if s.get("layout") != "OUTRO_EVENT"]

                        if slides and intro_mode != "당부 말씀 슬라이드 생략" and slides[0].get("layout") in ("INTRO_1TOP_3BOT", "INTRO_4GRID"):
                            slides[0]["layout"] = "INTRO_1TOP_3BOT"
                            if st.session_state.get("intro_full_slide_bytes") and "통째로" in intro_mode:
                                slides[0]["custom_image_bytes"] = st.session_state["intro_full_slide_bytes"]
                            elif "PPTX 업로드" in intro_mode:
                                slides[0]["cards"] = [
                                    {"header": "생산본부", "sub": "생산본부장", "body": ldr_prod},
                                    {"header": "유제품생산부문", "sub": "유제품생산부문장", "body": ldr_dairy},
                                    {"header": "상온제품생산부문", "sub": "상온제품생산부문장", "body": ldr_ambient},
                                    {"header": "품질안전부문", "sub": "품질안전부문장", "body": ldr_qc}
                                ]

                        if include_outro:
                            slides.append(
                                build_fixed_event_slide(
                                    edu_month_num,
                                    ev_rank1,
                                    ev_rank2,
                                    ev_rank3,
                                    ev_prize_amount,
                                    dialogue_mode=gemini_dialogue,
                                    year_int=edu_year_num
                                )
                            )

                        with st.spinner(f"2/2단계: 약 {target_video_mins}분 분량 [{mode_btn_label}] 대본 심층 확장 및 [{VISUAL_OMNI_MODEL}] 3D 도면 생성 중..."):
                            slides = expand_scripts_for_target_duration(
                                slides,
                                topic=topic,
                                edu_year_num=edu_year_num,
                                edu_month_str=edu_month_str,
                                target_minutes=target_video_mins,
                                voice_speed=voice_speed,
                                extra_source_text=f"{intro_custom_text}\n\n{combined_text}",
                                dialogue_mode=gemini_dialogue,
                                edu_type_label="정기 위생교육"
                            )
                            slides = enforce_opening_greeting(slides, dialogue_mode=gemini_dialogue)
                            slides = enforce_edu_year_consistency(slides, edu_year_num, edu_month_num)

                            local_custom_fonts = dict(st.session_state.get("custom_font_paths", {}))

                            def _fill_visual(idx_s, s_obj):
                                if s_obj.get("layout") in ("SPLIT_VISUAL", "COVER") and not s_obj.get("visual_bytes"):
                                    s_obj["visual_bytes"] = generate_ai_illustration(
                                        s_obj,
                                        topic,
                                        theme_mode,
                                        openai_key=openai_key_input,
                                        gemini_key=GEMINI_API_KEY,
                                        custom_font_paths=local_custom_fonts
                                    )
                                return idx_s, s_obj

                            with ThreadPoolExecutor(max_workers=3) as vis_exec:
                                vis_futures = [vis_exec.submit(_fill_visual, i, s) for i, s in enumerate(slides)]
                                for vf in as_completed(vis_futures):
                                    r_i, r_s = vf.result()
                                    slides[r_i] = r_s

                        pure_chars = sum(len(re.sub(r'(진행자|파트너)\s*:\s*', '', str(s.get("script", ""))).strip()) for s in slides)
                        est_min_done = (pure_chars / (420.0 * voice_speed)) + (len(slides) * 0.6 / 60.0)
                        st.session_state["slides_data"] = slides
                        st.session_state["pre_calc_log"] = pre_log
                        st.session_state["final_video_bytes"] = None
                        st.session_state["final_pptx_bytes"] = None
                        st.session_state["hygiene_quiz_bundle"] = None
                        st.session_state["active_edu_meta"] = {
                            "year": edu_year_num,
                            "month": edu_month_num,
                            "month_str": edu_month_str,
                            "period_str": edu_ym_full_str,
                            "ym_footer": f"{edu_year_num}년 {edu_month_num:02d}월",
                            "file_tag": f"{edu_year_num}년_{edu_month_str}_위생교육",
                            "topic": topic
                        }
                        st.success(f"총 {len(slides)}장 생성 완료! ({edu_ym_full_str} 기준 · 순수 대사 {pure_chars:,}자 · 예상 시간 약 {est_min_done:.1f}분) [2번 탭] 미리보기 및 [4번 탭] 평가 문제 출제를 확인하세요.")
                else:
                    if not existing_pdf_file:
                        st.warning("PDF 파일을 먼저 업로드해주세요.")
                    elif not PYMUPDF_AVAILABLE:
                        st.error("requirements.txt에 PyMuPDF를 추가해주세요.")
                    else:
                        with st.spinner(f"PDF 고해상도 추출 및 {edu_ym_full_str} 기준 목표 {target_video_mins}분 [{mode_btn_label}] 대본 생성 중..."):
                            has_intro_flag = (intro_mode != "당부 말씀 슬라이드 생략")
                            pages_info = extract_pages_from_pdf(existing_pdf_file.getvalue())
                            scripts_list = generate_scripts_for_existing_pdf(
                                pages_info,
                                edu_year_num,
                                edu_month_str,
                                topic,
                                dialogue_mode=gemini_dialogue,
                                has_intro_before=has_intro_flag
                            )
                            built_slides = []

                            if has_intro_flag:
                                if "통째로" in intro_mode:
                                    intro_sc = (
                                        f"진행자: {MANDATORY_OPENING_LINE} {edu_ym_full_str} 정기 위생교육 시작에 앞서 생산본부장님과 각 부문장님들의 당부 말씀을 함께 살펴보겠습니다. {intro_custom_text}\n"
                                        f"파트너: 네, 현장에서 꼭 마음에 새기고 실천해야 할 핵심 당부 말씀이네요! 그럼 본격적인 교육을 시작해 볼까요?"
                                        if gemini_dialogue else
                                        f"{MANDATORY_OPENING_LINE} {edu_ym_full_str} 정기 위생교육을 시작하기에 앞서, 생산본부장님과 각 부문장님들의 당부 말씀을 먼저 전해드립니다. {intro_custom_text}"
                                    )
                                else:
                                    intro_sc = (
                                        f"진행자: {MANDATORY_OPENING_LINE} {edu_ym_full_str} 정기 위생교육 시작에 앞서 생산본부장님과 각 부문장님들의 당부 말씀을 함께 짚어보겠습니다. 먼저 생산본부장님께서는 {ldr_prod}\n"
                                        f"파트너: 네, 이어서 유제품생산부문장님께서는 {ldr_dairy} 그리고 상온제품생산부문장님께서는 {ldr_ambient}\n"
                                        f"진행자: 끝으로 품질안전부문장님께서는 {ldr_qc} 라고 강조해 주셨습니다. 현장에서 꼭 함께 실천해 주시길 바랍니다!"
                                        if gemini_dialogue else
                                        f"{MANDATORY_OPENING_LINE} {edu_ym_full_str} 정기 위생교육을 시작하기에 앞서, 생산본부장님과 각 부문장님들의 당부 말씀을 먼저 전해드립니다. {ldr_prod} 이어서 유제품생산부문장님께서는 {ldr_dairy} 상온제품생산부문장님께서는 {ldr_ambient} 끝으로 품질안전부문장님께서는 {ldr_qc}"
                                    )

                                intro_slide_obj = {
                                    "layout": "INTRO_1TOP_3BOT",
                                    "type": "INTRO",
                                    "title": "월간 위생교육 전 당부말씀",
                                    "cards": [
                                        {"header": "생산본부", "sub": "생산본부장", "body": ldr_prod},
                                        {"header": "유제품생산부문", "sub": "유제품생산부문장", "body": ldr_dairy},
                                        {"header": "상온제품생산부문", "sub": "상온제품생산부문장", "body": ldr_ambient},
                                        {"header": "품질안전부문", "sub": "품질안전부문장", "body": ldr_qc}
                                    ],
                                    "script": intro_sc
                                }
                                if st.session_state.get("intro_full_slide_bytes") and "통째로" in intro_mode:
                                    intro_slide_obj["custom_image_bytes"] = st.session_state["intro_full_slide_bytes"]
                                built_slides.append(intro_slide_obj)

                            pdf_full_txt = "\n\n".join([f"[슬라이드 {p['page_num']}]\n{p['text']}" for p in pages_info])
                            for idx, p_info in enumerate(pages_info):
                                matched_script = scripts_list[idx].get("script", "") if idx < len(scripts_list) else p_info["text"]
                                matched_title = scripts_list[idx].get("title", f"슬라이드 {p_info['page_num']}") if idx < len(scripts_list) else f"슬라이드 {p_info['page_num']}"
                                built_slides.append({
                                    "layout": "CUSTOM_PDF_PAGE",
                                    "type": "BODY",
                                    "title": matched_title,
                                    "content": p_info["text"],
                                    "custom_image_bytes": p_info["image_bytes"],
                                    "script": matched_script
                                })

                            if include_outro:
                                built_slides.append(
                                    build_fixed_event_slide(
                                        edu_month_num,
                                        ev_rank1,
                                        ev_rank2,
                                        ev_rank3,
                                        ev_prize_amount,
                                        dialogue_mode=gemini_dialogue,
                                        year_int=edu_year_num
                                    )
                                )

                            built_slides = expand_scripts_for_target_duration(
                                built_slides,
                                topic=topic,
                                edu_year_num=edu_year_num,
                                edu_month_str=edu_month_str,
                                target_minutes=target_video_mins,
                                voice_speed=voice_speed,
                                extra_source_text=f"{intro_custom_text}\n\n{pdf_full_txt}",
                                dialogue_mode=gemini_dialogue,
                                edu_type_label="정기 위생교육"
                            )
                            built_slides = enforce_opening_greeting(built_slides, dialogue_mode=gemini_dialogue)
                            built_slides = enforce_edu_year_consistency(built_slides, edu_year_num, edu_month_num)

                            pure_chars = sum(len(re.sub(r'(진행자|파트너)\s*:\s*', '', str(s.get("script", ""))).strip()) for s in built_slides)
                            est_min_done = (pure_chars / (420.0 * voice_speed)) + (len(built_slides) * 0.6 / 60.0)
                            st.session_state["slides_data"] = built_slides
                            st.session_state["final_video_bytes"] = None
                            st.session_state["final_pptx_bytes"] = None
                            st.session_state["hygiene_quiz_bundle"] = None
                            st.session_state["active_edu_meta"] = {
                                "year": edu_year_num,
                                "month": edu_month_num,
                                "month_str": edu_month_str,
                                "period_str": edu_ym_full_str,
                                "ym_footer": f"{edu_year_num}년 {edu_month_num:02d}월",
                                "file_tag": f"{edu_year_num}년_{edu_month_str}_위생교육",
                                "topic": topic
                            }
                            st.success(f"총 {len(built_slides)}장 준비 완료! ({edu_ym_full_str} 기준 · 순수 대사 {pure_chars:,}자 · 예상 시간 약 {est_min_done:.1f}분) [2번 탭] 및 [4번 탭]으로 이동하세요.")

        # ---------------------------------------------------------
        # [모드 B] 🛡️ 분기별 HACCP·CCP 정기교육
        # ---------------------------------------------------------
        else:
            default_q_idx = (int(today_dt.month) - 1) // 3
            col_h0, col_h1, col_h2, col_h3, col_h4 = st.columns([0.85, 1.0, 0.8, 1.85, 1.2])
            with col_h0:
                h_year = st.number_input("교육 기준 연도:", min_value=2024, max_value=2035, value=int(today_dt.year), step=1, key="hac_year")
            with col_h1:
                h_quarter = st.selectbox("교육 분기:", ["1분기", "2분기", "3분기", "4분기"], index=default_q_idx, key="hac_q")
            with col_h2:
                h_month = st.number_input("시행 월:", min_value=1, max_value=12, value=int(today_dt.month), step=1, key="hac_month")
            with col_h3:
                h_main_title = st.text_input(
                    "표지 메인 교육 제목:",
                    value="식품안전관리인증기준(HACCP) 시스템 실무 및 CCP 모니터링 행동 지침",
                    key="hac_main_title"
                )
            with col_h4:
                h_target_mins = st.slider(
                    "⏱️ 목표 교육 시간 (분):",
                    min_value=6,
                    max_value=20,
                    value=13,
                    step=1,
                    key="hac_mins",
                    help="PART 1 이론과 PART 2 팀별 CCP 기준 Q&A 대화를 합쳐 목표 시간(10~15분)을 정상 말속도로 채웁니다."
                )

            h_period_label = f"{h_year}년 {h_quarter}({h_month}월)"
            h_footer_ym = f"{h_year}년 {h_month:02d}월 ({h_quarter})"

            st.markdown("### 📘 Step 1. [PART 01] 분기별 HACCP 이론 파트 설정 (매 분기 자유 변경)")
            part1_mode = st.radio(
                "PART 1 이론 슬라이드 구성 방식 선택:",
                [
                    "✨ 새 주제로 AI 맞춤 제작 (예: 스마트 HACCP 및 도입 방법의 이해 / 참고자료 첨부 또는 격리형 최신 웹 검색)",
                    "📚 표준 HACCP 핵심 이론 4장 즉시 사용 (HA·CCP 정의 / 글로벌 적용 대상 / 도입 효과 / 12절차 기본 내장)",
                    "📄 이미 완성된 PART 1 이론 PDF 업로드 (원본 이론 장표 디자인 그대로 앞부분에 결합)"
                ],
                index=0,
                key="hac_p1_mode"
            )

            part1_topic = "HACCP의 이해 및 사전 예방적 식품안전 관리"
            part1_slide_cnt = 4
            use_p1_web_search = False
            p1_sources = []
            p1_extra_txt = ""
            p1_pdf_only = None

            if "새 주제로 AI" in part1_mode:
                c_p1a, c_p1b = st.columns([1.25, 1])
                with c_p1a:
                    part1_topic = st.text_input(
                        "이번 분기 PART 1 핵심 이론 주제:",
                        value="스마트 HACCP(Smart HACCP) 개념 및 현장 도입·운영 방법의 이해",
                        key="hac_p1_topic"
                    )
                    part1_slide_cnt = st.slider("PART 1 이론 슬라이드 생성 장수:", min_value=2, max_value=7, value=4, key="hac_p1_cnt")
                    use_p1_web_search = st.checkbox(
                        "🌐 오늘 날짜 기준 실시간 웹 검색(식약처·인증원 최신 자료) 반영 (※ PART 1 이론 생성에만 100% 격리 작동)",
                        value=True,
                        key="hac_p1_web",
                        help="체크 시 PART 1 이론 슬라이드를 만들 때만 구글 검색을 참조합니다. PART 2 팀별 CCP 표 및 평가 문제에는 절대 개입하지 않습니다."
                    )
                with c_p1b:
                    p1_sources = st.file_uploader(
                        "PART 1 참고 문서/영상 업로드 (선택 · 미첨부 시 주제만으로 자동 생성):",
                        type=["pdf", "pptx", "mp4"],
                        accept_multiple_files=True,
                        key="hac_p1_files"
                    )
                    p1_extra_txt = st.text_area(
                        "PART 1에 꼭 포함할 강조 문구 / 개정 사항 메모 (선택):",
                        height=95,
                        placeholder="예: 중요관리점 자동 기록·관리 및 데이터 위·변조 방지 핵심 강조 등",
                        key="hac_p1_memo"
                    )
            elif "표준 HACCP" in part1_mode:
                part1_topic = "HACCP의 이해 (정의 · 글로벌 적용 대상 · 도입 효과 · 12절차)"
                st.info("✅ 검증된 표준 HACCP 개요 4장(HA·CCP 정의, 글로벌 표준 및 적용 대상, 업체 측면 도입 효과, 7원칙 12절차)이 자동 배정됩니다.")
            else:
                part1_topic = st.text_input("목차에 표기할 PART 1 주제명:", value="HACCP 시스템 이론 및 실무 이해", key="hac_p1_pdf_topic")
                p1_pdf_only = st.file_uploader("PART 1 이론 전용 PDF 파일 업로드:", type=["pdf"], key="hac_p1_pdf_up")

            st.markdown("---")

            st.markdown("### 📊 Step 2. [PART 02] 팀·품목별 CCP 모니터링 마스터 표 관리 (엑셀 연동 & 소속 팀별 평가 문제 직결)")
            st.caption("동일한 **[슬라이드_순서]**와 **[팀_품목명]**은 한 슬라이드 표에 병합되며, **[4번 탭]**에서는 괄호 앞 **소속 팀 단위**(예: `유제품가공팀`, `상온제품가공1팀` 등)로 묶여 분기 로테이션 또는 연간 문제은행 평가 문제가 출제됩니다.")

            col_ex1, col_ex2, col_ex3 = st.columns([1.4, 1.0, 0.8])
            with col_ex1:
                uploaded_ccp_excel = st.file_uploader(
                    "📤 PC에서 관리 중인 CCP 마스터 엑셀(.xlsx / .csv) 업로드 (업로드 즉시 아래 표에 반영):",
                    type=["xlsx", "csv"],
                    key="ccp_excel_uploader"
                )
                if uploaded_ccp_excel is not None:
                    ex_sig = f"{uploaded_ccp_excel.name}_{uploaded_ccp_excel.size}"
                    if st.session_state.get("last_ccp_excel_sig") != ex_sig:
                        try:
                            loaded_df = load_ccp_df_from_excel(uploaded_ccp_excel)
                            if not loaded_df.empty:
                                st.session_state["ccp_master_df"] = loaded_df
                                st.session_state["last_ccp_excel_sig"] = ex_sig
                                st.session_state["ccp_team_quiz_bundles"] = {}
                                st.session_state["ccp_team_bank_pools"] = {}
                                st.success(f"✅ `{uploaded_ccp_excel.name}` 로드 완료! (총 {len(loaded_df)}개 CCP 행 반영됨)")
                            else:
                                st.warning("업로드된 파일에서 유효한 CCP 데이터 행을 찾지 못했습니다.")
                        except Exception as ex_err:
                            st.error(f"엑셀 파일 읽기 오류: {ex_err}")

            with col_ex2:
                st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
                excel_bytes_now = export_ccp_df_to_excel_bytes(st.session_state["ccp_master_df"])
                ext_dl = "xlsx" if OPENPYXL_AVAILABLE else "csv"
                mime_dl = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if OPENPYXL_AVAILABLE else "text/csv"
                st.download_button(
                    label=f"📥 현재 CCP 기준표 엑셀(.{ext_dl}) 다운로드",
                    data=excel_bytes_now,
                    file_name=f"연세유업_아산공장_HACCP_CCP_마스터기준표_{h_year}.xlsx" if OPENPYXL_AVAILABLE else f"연세유업_CCP_마스터_{h_year}.csv",
                    mime=mime_dl,
                    use_container_width=True
                )

            with col_ex3:
                st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
                if st.button("🔄 기본 9개 팀·품목 복원", use_container_width=True):
                    st.session_state["ccp_master_df"] = get_default_ccp_master_df()
                    st.session_state["last_ccp_excel_sig"] = None
                    st.session_state["ccp_team_quiz_bundles"] = {}
                    st.session_state["ccp_team_bank_pools"] = {}
                    st.rerun()

            with st.expander("➕ 새 팀(신규 슬라이드) 또는 기존 팀 내 신규 CCP 행 빠르게 추가하기"):
                cur_df_ref = st.session_state["ccp_master_df"]
                existing_teams = list(dict.fromkeys([str(t).strip() for t in cur_df_ref["팀_품목명"].tolist() if str(t).strip()]))
                next_slide_no = int(pd.to_numeric(cur_df_ref["슬라이드_순서"], errors="coerce").max() or 9) + 1

                qa_c1, qa_c2, qa_c3, qa_c4 = st.columns([1.1, 1.5, 0.9, 1.1])
                with qa_c1:
                    add_target_type = st.selectbox("추가 방식", ["신규 팀 슬라이드 추가", "기존 팀에 CCP 행 추가"], key="qa_type")
                with qa_c2:
                    if add_target_type == "기존 팀에 CCP 행 추가" and existing_teams:
                        qa_team = st.selectbox("대상 팀·품목 선택", existing_teams, key="qa_exist_team")
                        matched_ord = cur_df_ref[cur_df_ref["팀_품목명"] == qa_team]["슬라이드_순서"].iloc[0]
                        qa_ord = int(matched_ord)
                    else:
                        qa_team = st.text_input("신규 팀·품목명 입력", placeholder="예: 상온제품포장2팀(신규라인)", key="qa_new_team")
                        qa_ord = st.number_input("슬라이드 순서 번호", min_value=1, max_value=99, value=next_slide_no, step=1, key="qa_ord")
                with qa_c3:
                    qa_code = st.selectbox("CCP 구분", ["CCP-1B", "CCP-2B", "CCP-3B", "CCP-1P", "CCP-2P", "CCP-3P", "CCP-4P"], key="qa_code")
                with qa_c4:
                    qa_proc = st.text_input("CCP 공정명", placeholder="예: 금속검출기 / 살균", key="qa_proc")

                qa_c5, qa_c6, qa_c7 = st.columns([1.0, 1.2, 1.2])
                with qa_c5:
                    qa_haz = st.text_area("위해요소", value="금속성 이물" if "P" in qa_code else "장출혈성 대장균,\n리스테리아 모노사이토제네스", height=75, key="qa_haz")
                with qa_c6:
                    qa_lim = st.text_area("한계기준 (CL)", placeholder="예: Fe 1.5mm, SUS 2.5mm 이상 불검출", height=75, key="qa_lim")
                with qa_c7:
                    qa_mon = st.text_area("모니터링 방법 및 주기", placeholder="예: 작업 시작 전, 종료 후 / 2시간 간격", height=75, key="qa_mon")

                qa_act = st.text_area("한계기준 이탈 시 개선조치", placeholder="① 즉시 작업 중지 및 보고...\n② 해당 생산분 격리 및 재검/폐기...", height=85, key="qa_act")
                qa_note = st.text_input("슬라이드 하단 주석 (선택)", placeholder="예: *특정 포장기에 한함 (없으면 비워두세요)", key="qa_note")

                if st.button("✅ 위 내용으로 CCP 마스터 표에 행 추가", use_container_width=True):
                    if not str(qa_team).strip():
                        st.warning("팀·품목명을 입력해주세요.")
                    else:
                        new_row_df = pd.DataFrame([{
                            "슬라이드_순서": int(qa_ord),
                            "사용여부": "Y",
                            "팀_품목명": str(qa_team).strip(),
                            "구분": str(qa_code).strip(),
                            "CCP 공정명": str(qa_proc).strip(),
                            "위해요소": str(qa_haz).strip(),
                            "한계기준": str(qa_lim).strip(),
                            "모니터링 방법 및 주기": str(qa_mon).strip(),
                            "한계기준 이탈 시 개선조치": str(qa_act).strip(),
                            "슬라이드 하단 주석": str(qa_note).strip()
                        }], columns=CCP_MASTER_COLUMNS)
                        st.session_state["ccp_master_df"] = pd.concat([st.session_state["ccp_master_df"], new_row_df], ignore_index=True)
                        st.success(f"`{qa_team}` ({qa_code}) 항목이 마스터 표에 추가되었습니다!")
                        st.rerun()

            edited_ccp_df = st.data_editor(
                st.session_state["ccp_master_df"],
                num_rows="dynamic",
                use_container_width=True,
                height=420,
                column_config={
                    "슬라이드_순서": st.column_config.NumberColumn("순서", min_value=1, max_value=99, step=1, width="small"),
                    "사용여부": st.column_config.SelectboxColumn("사용", options=["Y", "N"], default="Y", width="small"),
                    "팀_품목명": st.column_config.TextColumn("팀·품목명 (슬라이드 단위)", width="medium"),
                    "구분": st.column_config.TextColumn("구분", width="small"),
                    "CCP 공정명": st.column_config.TextColumn("CCP 공정", width="small"),
                    "위해요소": st.column_config.TextColumn("위해요소", width="medium"),
                    "한계기준": st.column_config.TextColumn("한계기준 (CL)", width="medium"),
                    "모니터링 방법 및 주기": st.column_config.TextColumn("모니터링 주기", width="medium"),
                    "한계기준 이탈 시 개선조치": st.column_config.TextColumn("한계기준 이탈 시 개선조치", width="large"),
                    "슬라이드 하단 주석": st.column_config.TextColumn("하단 주석", width="medium")
                },
                key="ccp_table_live_editor"
            )
            st.session_state["ccp_master_df"] = edited_ccp_df

            active_rows_df = edited_ccp_df[edited_ccp_df["사용여부"].astype(str).str.upper() != "N"]
            active_teams_list = list(dict.fromkeys([str(x).strip() for x in active_rows_df["팀_품목명"].tolist() if str(x).strip()]))
            grouped_base_teams_preview = group_active_ccp_by_base_team(edited_ccp_df)
            base_team_names_preview = [g["team_name"] for g in grouped_base_teams_preview]
            st.info(
                f"📌 **PART 2 슬라이드:** 총 **{len(active_teams_list)}장** ({len(active_rows_df)}개 CCP)  |  "
                f"📝 **소속 팀별 평가 문제 묶음([4번 탭]):** 총 **{len(base_team_names_preview)}개 소속 팀** (`{', '.join(base_team_names_preview)}`)"
            )

            st.markdown("---")
            with st.expander("⚙️ Step 3. 선택 옵션 (클로징 무결점 행동 수칙 / 이벤트 안내 추가 여부 — 기본값: 당부말씀·이벤트 제외)"):
                h_add_closing_summary = st.checkbox("마지막 장에 'CCP 모니터링 담당자 4대 무결점 행동 수칙' 마무리 슬라이드 추가", value=True, key="hac_close_chk")
                h_add_quiz_event = st.checkbox("마지막 장에 퀴즈 만점자 경품 이벤트 슬라이드도 추가 (기본 제외)", value=False, key="hac_ev_chk")
                if h_add_quiz_event:
                    hc_e1, hc_e2, hc_e3, hc_e4 = st.columns([1, 1, 1, 1.5])
                    with hc_e1:
                        h_ev_r1 = st.number_input("당첨 순번 1", min_value=1, max_value=500, value=int(h_month), step=1, key="hev1")
                    with hc_e2:
                        h_ev_r2 = st.number_input("당첨 순번 2", min_value=1, max_value=500, value=int(h_month) + 30, step=1, key="hev2")
                    with hc_e3:
                        h_ev_r3 = st.number_input("당첨 순번 3", min_value=1, max_value=500, value=int(h_month) + 60, step=1, key="hev3")
                    with hc_e4:
                        h_ev_prize = st.text_input("경품 강조 금액", value="10,000원", key="hev_p")

            st.markdown("<br>", unsafe_allow_html=True)
            mode_btn_label = "NotebookLM 2인 남성 대담" if gemini_dialogue else "중저음 남성 강사 구어체"
            if st.button(f"🚀 {h_period_label} HACCP·CCP 교육 · 목표 {h_target_mins}분 [{mode_btn_label}] 전체 슬라이드 일괄 생성", type="primary", use_container_width=True):
                if not GEMINI_API_KEY:
                    st.error("Streamlit Secrets에 GOOGLE_API_KEY 또는 GEMINI_API_KEY를 설정해주세요.")
                elif len(active_teams_list) == 0:
                    st.warning("PART 2 표에서 최소 1개 이상의 팀·품목 행이 사용여부 'Y' 상태여야 합니다.")
                elif "완성된 PART 1 이론 PDF" in part1_mode and not p1_pdf_only:
                    st.warning("PART 1 이론 전용 PDF 파일을 업로드하거나 다른 PART 1 구성 방식을 선택해주세요.")
                else:
                    p1_err = None
                    pre_log_haccp = ""

                    header_slides = build_haccp_cover_and_toc_slides(
                        edu_period_str=h_period_label,
                        main_title=h_main_title,
                        part1_topic=part1_topic,
                        active_team_count=len(active_teams_list),
                        dialogue_mode=gemini_dialogue,
                        has_intro_before=False
                    )

                    part1_slides = []
                    p1_ref_text_accum = p1_extra_txt
                    if "새 주제로 AI" in part1_mode:
                        search_tag = "실시간 식약처·인증원 웹 검색 연동" if use_p1_web_search else "첨부 자료·표준 지식 기반"
                        with st.spinner(f"1/3단계: PART 1 이론('{part1_topic}') 슬라이드 {part1_slide_cnt}장 설계 중 ({search_tag})..."):
                            g_files_p1 = []
                            for f in p1_sources:
                                ext = os.path.splitext(f.name)[1].lower()
                                if ext == ".pptx":
                                    ptxt, _ = extract_text_and_Media_from_pptx(f)
                                    p1_ref_text_accum += f"\n\n[PART 1 참고 PPTX ({f.name})]:\n{ptxt}"
                                elif ext == ".pdf" and PYMUPDF_AVAILABLE:
                                    ppages = extract_pages_from_pdf(f.getvalue())
                                    ptxt = "\n\n".join([f"[p.{p['page_num']}]\n{p['text']}" for p in ppages if p.get("text")])
                                    p1_ref_text_accum += f"\n\n[PART 1 참고 PDF ({f.name})]:\n{ptxt}"
                                elif ext == ".mp4":
                                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                                        tmp.write(f.getbuffer())
                                        t_p = tmp.name
                                    try:
                                        g_files_p1.append(build_inline_video_part(t_p))
                                    finally:
                                        if os.path.exists(t_p):
                                            os.remove(t_p)
                                else:
                                    g_files_p1.append(types.Part.from_bytes(data=f.getvalue(), mime_type="application/pdf"))

                            part1_slides, pre_log_haccp, p1_err = generate_haccp_part1_slides(
                                part1_topic=part1_topic,
                                edu_period_str=h_period_label,
                                part1_slide_count=part1_slide_cnt,
                                uploaded_gemini_files=g_files_p1,
                                extra_source_text=p1_ref_text_accum,
                                dialogue_mode=gemini_dialogue,
                                use_web_search=use_p1_web_search
                            )
                    elif "표준 HACCP" in part1_mode:
                        part1_slides = get_default_haccp_part1_slides(dialogue_mode=gemini_dialogue)
                    else:
                        if not PYMUPDF_AVAILABLE:
                            p1_err = "PDF 처리를 위해 requirements.txt에 PyMuPDF가 필요합니다."
                        else:
                            with st.spinner("1/3단계: 업로드된 PART 1 이론 PDF 고해상도 변환 및 대본 추출 중..."):
                                p1_pages = extract_pages_from_pdf(p1_pdf_only.getvalue())
                                p1_scripts = generate_scripts_for_existing_pdf(
                                    p1_pages,
                                    h_year,
                                    f"{h_month}월",
                                    part1_topic,
                                    dialogue_mode=gemini_dialogue,
                                    has_intro_before=True,
                                    edu_type_label="정기 HACCP 교육"
                                )
                                for idx_p, pg in enumerate(p1_pages):
                                    m_sc = p1_scripts[idx_p].get("script", "") if idx_p < len(p1_scripts) else pg["text"]
                                    m_ti = p1_scripts[idx_p].get("title", f"PART 1 이론 {pg['page_num']}") if idx_p < len(p1_scripts) else f"PART 1 이론 {pg['page_num']}"
                                    part1_slides.append({
                                        "layout": "CUSTOM_PDF_PAGE",
                                        "type": "BODY",
                                        "title": m_ti,
                                        "content": pg["text"],
                                        "custom_image_bytes": pg["image_bytes"],
                                        "script": m_sc
                                    })

                    if p1_err:
                        st.error(p1_err)
                    else:
                        part2_slides = build_ccp_part2_slides_from_df(edited_ccp_df, dialogue_mode=gemini_dialogue)

                        all_haccp_slides = header_slides + part1_slides + part2_slides
                        if h_add_closing_summary:
                            all_haccp_slides.append(build_haccp_closing_slide(h_period_label, len(active_teams_list), dialogue_mode=gemini_dialogue))
                        if h_add_quiz_event:
                            all_haccp_slides.append(
                                build_fixed_event_slide(
                                    h_month,
                                    h_ev_r1,
                                    h_ev_r2,
                                    h_ev_r3,
                                    h_ev_prize,
                                    dialogue_mode=gemini_dialogue,
                                    year_int=h_year,
                                    edu_label="정기 HACCP 교육"
                                )
                            )

                        with st.spinner(f"2/3단계: 총 {len(all_haccp_slides)}장 슬라이드에 대해 목표 {h_target_mins}분 맞춤 Q&A 구어체 대본 작성 및 3D 도면 생성 중..."):
                            ccp_text_dump = edited_ccp_df[edited_ccp_df["사용여부"].astype(str).str.upper() != "N"].to_string(index=False)
                            all_haccp_slides = expand_scripts_for_target_duration(
                                all_haccp_slides,
                                topic=f"{part1_topic} 및 부서별 CCP 모니터링 실무",
                                edu_year_num=h_year,
                                edu_month_str=f"{h_quarter} {h_month}월",
                                target_minutes=h_target_mins,
                                voice_speed=voice_speed,
                                extra_source_text=f"{p1_ref_text_accum}\n\n[아산공장 확정 CCP 마스터 기준표]:\n{ccp_text_dump}",
                                dialogue_mode=gemini_dialogue,
                                edu_type_label="현장 실무자 및 CCP 담당자 정기 교육"
                            )
                            all_haccp_slides = enforce_opening_greeting(all_haccp_slides, dialogue_mode=gemini_dialogue)
                            all_haccp_slides = enforce_edu_year_consistency(
                                all_haccp_slides,
                                h_year,
                                h_month,
                                custom_ym_label=h_footer_ym
                            )

                            local_custom_fonts = dict(st.session_state.get("custom_font_paths", {}))

                            def _fill_haccp_vis(idx_s, s_obj):
                                if s_obj.get("layout") in ("SPLIT_VISUAL", "COVER") and not s_obj.get("visual_bytes"):
                                    s_obj["visual_bytes"] = generate_ai_illustration(
                                        s_obj,
                                        part1_topic,
                                        theme_mode,
                                        openai_key=openai_key_input,
                                        gemini_key=GEMINI_API_KEY,
                                        custom_font_paths=local_custom_fonts
                                    )
                                return idx_s, s_obj

                            with ThreadPoolExecutor(max_workers=3) as vis_exec:
                                vis_futures = [vis_exec.submit(_fill_haccp_vis, i, s) for i, s in enumerate(all_haccp_slides)]
                                for vf in as_completed(vis_futures):
                                    r_i, r_s = vf.result()
                                    all_haccp_slides[r_i] = r_s

                        pure_chars = sum(len(re.sub(r'(진행자|파트너)\s*:\s*', '', str(s.get("script", ""))).strip()) for s in all_haccp_slides)
                        est_min_done = (pure_chars / (420.0 * voice_speed)) + (len(all_haccp_slides) * 0.6 / 60.0)
                        st.session_state["slides_data"] = all_haccp_slides
                        st.session_state["pre_calc_log"] = pre_log_haccp
                        st.session_state["final_video_bytes"] = None
                        st.session_state["final_pptx_bytes"] = None
                        st.session_state["active_edu_meta"] = {
                            "year": h_year,
                            "month": h_month,
                            "month_str": f"{h_month}월",
                            "period_str": h_period_label,
                            "ym_footer": h_footer_ym,
                            "file_tag": f"{h_year}년_{h_quarter}_{h_month}월_HACCP교육",
                            "topic": part1_topic
                        }
                        st.success(f"🎉 총 {len(all_haccp_slides)}장 생성 완료! (순수 대사 {pure_chars:,}자 · 예상 시간 약 {est_min_done:.1f}분) [2번 탭] 미리보기 및 [4번 탭] 소속 팀별 하이브리드 CCP 평가 문제를 확인하세요.")

    meta_now = st.session_state.get("active_edu_meta") or {}
    cur_period_label = meta_now.get("period_str", f"{today_dt.year}년 {today_dt.month}월")
    cur_month_only = meta_now.get("month_str", f"{today_dt.month}월")
    cur_ym_footer = meta_now.get("ym_footer", f"{today_dt.year}년 {today_dt.month:02d}월")
    cur_file_tag = meta_now.get("file_tag", f"{today_dt.year}년_{today_dt.month}월_교육")
    cur_topic_ref = meta_now.get("topic", "식품안전 위생 및 HACCP 관리")

    # ==========================================
    # 탭 2: Full-HD 슬라이드 미리보기 & 대화 대본/표/도면 편집
    # ==========================================
    with tab2:
        if not st.session_state.get("slides_data"):
            st.info("먼저 [1번 탭]에서 슬라이드 생성을 실행해 주십시오.")
        else:
            total_s = len(st.session_state["slides_data"])
            pure_total_chars = sum(len(re.sub(r'(진행자|파트너)\s*:\s*', '', str(s.get("script", ""))).strip()) for s in st.session_state["slides_data"])
            est_total_sec = int((pure_total_chars / (7.0 * voice_speed)) + (total_s * 0.6))
            est_mm, est_ss = divmod(est_total_sec, 60)

            st.markdown("### 🖥️ Full-HD(1920×1080) 슬라이드 미리보기 및 대본·CCP 표·3D 도면 편집")
            st.info(
                f"⏱️ **현재 대본 분량 진단 ({cur_period_label} 기준):** 총 **{total_s}장** | 순수 대사 **{pure_total_chars:,}자** "
                f"➡️ 현재 속도(`{voice_speed:.2f}x`) 기준 **예상 영상 길이: 약 {est_mm}분 {est_ss:02d}초** "
                f"({'NotebookLM 2인 남성 대담 모드' if gemini_dialogue else '1인 중저음 남성 강사 모드'})"
            )

            updated_slides = []

            with tempfile.TemporaryDirectory() as preview_dir:
                for idx, slide in enumerate(st.session_state["slides_data"]):
                    slide["edu_ym_label"] = cur_ym_footer
                    cur_pure_len = len(re.sub(r'(진행자|파트너)\s*:\s*', '', str(slide.get("script", ""))).strip())
                    cur_sec = int(cur_pure_len / (7.0 * voice_speed))
                    is_expanded = (idx in (0, 1, total_s - 1))
                    with st.expander(f"슬라이드 {idx + 1} [{slide.get('layout', 'SLIDE')}] : {slide.get('title', '')} ({cur_pure_len}자 · 약 {cur_sec}초)", expanded=is_expanded):
                        col_p1, col_p2 = st.columns([1.2, 1])
                        with col_p2:
                            new_title = st.text_input("슬라이드 제목", value=slide.get("title", ""), key=f"t_{idx}")
                            slide["title"] = new_title

                            if slide.get("layout") in ("COVER", "PART_DIVIDER"):
                                new_sub = st.text_input("부제목 (교육 시기·설명 표기)", value=slide.get("subtitle", ""), key=f"sub_{idx}")
                                slide["subtitle"] = new_sub

                            new_script = st.text_area(
                                "성우 대본 (`진행자:`=중저음 남성 곽정혁 / `파트너:`=보조 남성 진행자)",
                                value=slide.get("script", ""),
                                height=195,
                                key=f"s_{idx}"
                            )
                            slide["script"] = new_script

                            if slide.get("layout") not in ("INTRO_1TOP_3BOT", "INTRO_4GRID", "OUTRO_EVENT", "CUSTOM_PDF_PAGE", "COVER", "PART_DIVIDER"):
                                b_label = "슬라이드 하단 적용 기준 주석" if slide.get("layout") == "CCP_MATRIX" else "하단 핵심 원칙 배너 문구"
                                new_bsum = st.text_input(
                                    f"{b_label} (길어도 글씨 크기 자동 조절됨)",
                                    value=slide.get("bottom_summary", ""),
                                    key=f"bs_{idx}"
                                )
                                slide["bottom_summary"] = new_bsum

                            if slide.get("layout") == "CCP_MATRIX" and slide.get("table_headers") and slide.get("table_rows"):
                                with st.expander("📝 이 슬라이드의 CCP 표 셀 문구 직접 수정"):
                                    t_df_local = pd.DataFrame(slide["table_rows"], columns=slide["table_headers"])
                                    edited_local_tbl = st.data_editor(t_df_local, use_container_width=True, key=f"ccp_sub_ed_{idx}")
                                    slide["table_rows"] = edited_local_tbl.fillna("").astype(str).values.tolist()

                            if slide.get("layout") in ("SPLIT_VISUAL", "COVER", "CARDS_3COL"):
                                new_v_prompt = st.text_input(
                                    "AI 3D 도면 생성 지시문 (우측 카드 내용과 자동 결합됨)",
                                    value=slide.get("visual_prompt", ""),
                                    key=f"vp_{idx}"
                                )
                                slide["visual_prompt"] = new_v_prompt

                                if st.button(f"🎨 이 슬라이드 3D 도면({VISUAL_OMNI_MODEL}) 다시 그리기", key=f"regen_v_{idx}", use_container_width=True):
                                    with st.spinner(f"슬라이드 {idx + 1}의 3D 맞춤 도면을 새로 생성하고 있습니다..."):
                                        slide["layout"] = "SPLIT_VISUAL" if slide.get("layout") != "COVER" else "COVER"
                                        slide["visual_bytes"] = generate_ai_illustration(
                                            slide,
                                            cur_topic_ref,
                                            theme_mode,
                                            openai_key=openai_key_input,
                                            gemini_key=GEMINI_API_KEY,
                                            custom_font_paths=st.session_state["custom_font_paths"]
                                        )

                            c_u1, c_u2 = st.columns(2)
                            with c_u1:
                                part_vis = st.file_uploader("좌측 그림만 현장사진으로 교체", type=["png", "jpg", "jpeg"], key=f"pv_{idx}")
                                if part_vis:
                                    slide["visual_bytes"] = part_vis.getvalue()
                                    if slide.get("layout") not in ("COVER", "CCP_MATRIX"):
                                        slide["layout"] = "SPLIT_VISUAL"
                            with c_u2:
                                full_rep = st.file_uploader("슬라이드 전체 이미지 통째 교체", type=["png", "jpg", "jpeg"], key=f"fr_{idx}")
                                if full_rep:
                                    slide["custom_image_bytes"] = full_rep.getvalue()

                        with col_p1:
                            preview_img_path = os.path.join(preview_dir, f"preview_{idx}.png")
                            create_slide_image_hd(slide, idx, total_s, preview_img_path, font_config, theme_mode, leader_photos=st.session_state["leader_photos"])
                            st.image(preview_img_path, caption=f"슬라이드 {idx + 1} (1920x1080 고해상도 통일형 스마트 폰트 렌더링)", use_container_width=True)

                        updated_slides.append(slide)

            st.session_state["slides_data"] = updated_slides

    # ==========================================
    # 탭 3: 고해상도 이미지 PPTX 및 중저음 남성 성우 MP4 렌더링
    # ==========================================
    with tab3:
        if not st.session_state.get("slides_data"):
            st.info("먼저 [1번 탭]에서 슬라이드 생성을 실행해 주십시오.")
        else:
            slides_to_render = st.session_state["slides_data"]
            st.markdown(f"### 🎬 최종 결과물 렌더링 및 다운로드 ({cur_period_label} · 총 {len(slides_to_render)}장 · 1920×1080 Full-HD)")

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("📊 1단계: 고해상도 이미지 슬라이드 PPTX 생성 (깨짐·잘림 0%)", use_container_width=True):
                    with st.spinner("1920x1080 고해상도 슬라이드 이미지 기반 PPTX 파일을 생성하고 있습니다..."):
                        st.session_state["final_pptx_bytes"] = generate_highres_image_pptx(
                            slides_to_render,
                            font_config,
                            theme_mode,
                            leader_photos=st.session_state["leader_photos"]
                        )
                        st.success("고해상도 이미지 PPTX 생성 완료! (발표자 노트에 전체 대본이 수록되어 있습니다)")

                if st.session_state.get("final_pptx_bytes"):
                    st.download_button(
                        label="📥 파워포인트(.pptx) 파일 다운로드",
                        data=st.session_state["final_pptx_bytes"],
                        file_name=f"연세유업_{cur_file_tag}_{datetime.date.today().strftime('%Y%m%d')}.pptx",
                        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                        use_container_width=True
                    )

            with col_b2:
                if st.button("🎥 2단계: 중저음 남성 성우 더빙 + Full-HD MP4 영상 렌더링", type="primary", use_container_width=True):
                    t_start = time.time()
                    with tempfile.TemporaryDirectory() as temp_dir:
                        total_cnt = len(slides_to_render)
                        p_bar = st.progress(0, text="병렬 엔진 가동: Full-HD 슬라이드 및 중저음 남성 오디오 동시 합성 중...")

                        media_results = [None] * total_cnt
                        local_leader_photos = dict(st.session_state.get("leader_photos", {}))
                        with ThreadPoolExecutor(max_workers=3) as executor:
                            futures = [
                                executor.submit(
                                    media_worker,
                                    idx,
                                    s_data,
                                    total_cnt,
                                    temp_dir,
                                    font_config,
                                    theme_mode,
                                    tts_config,
                                    local_leader_photos
                                )
                                for idx, s_data in enumerate(slides_to_render)
                            ]
                            done_cnt = 0
                            for future in as_completed(futures):
                                idx, img_p, aud_p = future.result()
                                media_results[idx] = (img_p, aud_p)
                                done_cnt += 1
                                p_bar.progress(done_cnt / (total_cnt + 1), text=f"({done_cnt}/{total_cnt}) 고해상도 화면 및 성우 오디오 합성 완료...")

                        p_bar.progress(total_cnt / (total_cnt + 1), text="최종 Full-HD MP4 교육 영상 병합 인코딩 중...")
                        v_clips, a_clips = [], []
                        try:
                            for img_path, audio_path in media_results:
                                a_clip = AudioFileClip(audio_path)
                                i_clip = ImageClip(img_path).set_duration(a_clip.duration + 0.6)
                                v_clips.append(i_clip.set_audio(a_clip))
                                a_clips.append(a_clip)

                            final_video = concatenate_videoclips(v_clips, method="compose")
                            out_mp4 = os.path.join(temp_dir, "yonsei_edu_hd.mp4")
                            final_video.write_videofile(
                                out_mp4,
                                fps=5,
                                codec="libx264",
                                audio_codec="aac",
                                preset="ultrafast",
                                threads=4,
                                ffmpeg_params=["-pix_fmt", "yuv420p"],
                                logger=None
                            )
                            with open(out_mp4, "rb") as f:
                                st.session_state["final_video_bytes"] = f.read()
                        finally:
                            for c in v_clips:
                                try:
                                    c.close()
                                except Exception:
                                    pass
                            for a in a_clips:
                                try:
                                    a.close()
                                except Exception:
                                    pass

                        p_bar.empty()
                        st.success(f"🎉 Full-HD 교육 영상 렌더링 완료! (총 소요시간: {time.time() - t_start:.1f}초)")

            if st.session_state.get("final_video_bytes"):
                st.markdown("---")
                st.video(st.session_state["final_video_bytes"])
                st.download_button(
                    label="📥 완성된 MP4 교육 영상 다운로드",
                    data=st.session_state["final_video_bytes"],
                    file_name=f"연세유업_{cur_file_tag}_영상_{datetime.date.today().strftime('%Y%m%d')}.mp4",
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True
                )

    # ==========================================
    # 탭 4: 정기 평가 문제(5문항) 자동 출제 (월간 위생교육 vs 소속 팀별 하이브리드 CCP 전용)
    # ==========================================
    with tab4:
        render_quiz_tab_ui(
            is_haccp_mode=is_haccp_mode,
            cur_period_label=cur_period_label,
            cur_month_only=cur_month_only,
            cur_file_tag=cur_file_tag,
            cur_topic_ref=cur_topic_ref,
            today_dt=today_dt
        )

if __name__ == "__main__":
    if check_password():
        main()
