"""Thành phần trình bày cho giao diện tham chiếu; không tính dự đoán."""
from html import escape

PATHS = {
    "heart": '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1.1-1.1a5.5 5.5 0 0 0-7.8 7.8L12 21l8.8-8.6a5.5 5.5 0 0 0 0-7.8Z"/><path d="M3 12h4l2-4 3 8 2-5 2 1h5"/>',
    "person": '<circle cx="12" cy="7" r="4" fill="currentColor" stroke="none"/><path d="M4 22v-3a8 8 0 0 1 16 0v3Z" fill="currentColor" stroke="none"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 2v6M17 2v6M3 11h18M7 15h2M13 15h3M7 18h2"/>',
    "gender": '<circle cx="9" cy="15" r="6"/><path d="M13 11 21 3M15 3h6v6"/>',
    "bmi": '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M7 8a7 7 0 0 1 10 0l-5 6Z"/><path d="m12 10 2-3"/>',
    "children": '<circle cx="12" cy="6" r="3"/><circle cx="4" cy="10" r="2"/><circle cx="20" cy="10" r="2"/><path d="M6 21v-4a6 6 0 0 1 12 0v4M1 21v-5a3 3 0 0 1 4-3M23 21v-5a3 3 0 0 0-4-3"/>',
    "smoke": '<path d="M2 16h16v4H2zM18 16h4v4h-4M18 12c-4-2 1-3-2-5M22 12c-4-2 1-3-2-6"/>',
    "pin": '<path d="M20 10c0 6-8 13-8 13S4 16 4 10a8 8 0 1 1 16 0Z" fill="currentColor" stroke="none"/><circle cx="12" cy="10" r="3" fill="white" stroke="none"/>',
    "coins": '<ellipse cx="15" cy="5" rx="7" ry="3"/><path d="M8 5v7c0 4 14 4 14 0V5M8 9c0 4 14 4 14 0"/><ellipse cx="8" cy="15" rx="7" ry="3"/><path d="M1 15v5c0 4 14 4 14 0v-5M1 18c0 4 14 4 14 0"/>',
    "network": '<circle cx="12" cy="4" r="3"/><circle cx="4" cy="20" r="3"/><circle cx="21" cy="20" r="3"/><path d="m11 7-6 10M14 7l6 10"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 11v7M12 6v1"/>',
}

def icon(name, size=26):
    return f'<svg class="mc-icon" width="{size}" height="{size}" viewBox="0 0 24 26" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{PATHS[name]}</svg>'

def header():
    return f'''<div class="mc-banner"><div class="mc-brand-icon">{icon('heart', 48)}</div>
    <div class="mc-banner-text"><h1>Dự đoán chi phí y tế cá nhân tại Hoa Kỳ</h1>
    <p>Ứng dụng Machine Learning có giải thích (XAI)</p></div>
    <div class="mc-window-dots"><i></i><i></i><i></i></div></div>'''

def panel_title(text, icon_name, subtitle=None):
    return f'<div class="mc-panel-title">{icon(icon_name, 30)}<div><h2>{escape(text)}</h2>' + (f'<p>{escape(subtitle)}</p>' if subtitle else '') + '</div></div>'

def field_label(text, icon_name):
    return f'<div class="mc-field-label">{icon(icon_name, 23)}<span>{escape(text)}:</span></div>'

