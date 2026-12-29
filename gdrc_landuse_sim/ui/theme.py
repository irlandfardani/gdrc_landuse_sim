"""Tema biru GDRC (spesifikasi 9.1). QSS hanya diterapkan pada widget plugin."""

NAVY = "#0F294A"
ROYAL = "#1E56A0"
HOVER = "#2B6CB0"
ICE = "#F4F7FB"
WHITE = "#FFFFFF"
BORDER = "#D0D7DE"
TEXT = "#1F2933"
MUTED = "#5B6B7C"
GOOD = "#2E7D32"
WARN = "#ED8A00"
BAD = "#C62828"

QSS = f"""
QWidget#GdrcRoot {{ background: {ICE}; color: {TEXT}; }}
QScrollArea, QScrollArea > QWidget > QWidget#GdrcPage {{ background: {ICE}; border: none; }}

QFrame#GdrcHeader {{ background: {NAVY}; border: none; }}
QLabel#GdrcTitle {{ color: {WHITE}; }}
QLabel#GdrcSubtitle {{ color: #C9D6E8; }}
QToolButton[header="true"] {{
    color: {WHITE}; background: transparent; border: 1px solid rgba(255,255,255,0.45);
    border-radius: 4px; padding: 2px 6px; }}
QToolButton[header="true"]:hover {{ background: rgba(255,255,255,0.15); }}
QToolButton[langbtn="true"] {{ color: #C9D6E8; background: transparent; border: 1px solid rgba(255,255,255,0.45);
    padding: 2px 8px; }}
QToolButton[langbtn="true"]:checked {{ color: {NAVY}; background: {WHITE}; font-weight: 700; }}
QToolButton[langbtn="true"]:hover:!checked {{ background: rgba(255,255,255,0.15); }}

QTabWidget#GdrcTabs::pane {{ border: none; background: {ICE}; }}
QTabWidget#GdrcTabs > QTabBar::tab {{
    background: #E3EAF3; color: {NAVY}; padding: 5px 6px; margin-right: 1px;
    border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabWidget#GdrcTabs > QTabBar::tab:selected {{ background: {ROYAL}; color: {WHITE}; }}
QTabWidget#GdrcTabs > QTabBar::tab:hover:!selected {{ background: #D3DFEE; }}

QFrame[card="true"] {{ background: {WHITE}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame[card="true"][muted="true"] {{ background: #FAFBFD; border: 1px dashed {BORDER}; }}
QLabel[cardTitle="true"] {{ color: {NAVY}; border: none; }}
QLabel[hint="true"] {{ color: {MUTED}; border: none; }}
QLabel[badge="soon"] {{ color: {ROYAL}; background: #EAF1FA; border: 1px solid #BFD3EC;
    border-radius: 8px; padding: 1px 7px; }}
QLabel[badge="ok"] {{ color: {GOOD}; background: #EAF5EB; border-radius: 8px; padding: 1px 7px; }}
QLabel[badge="warn"] {{ color: #8A5200; background: #FFF4E0; border-radius: 8px; padding: 1px 7px; }}
QLabel[badge="bad"] {{ color: {BAD}; background: #FDECEC; border-radius: 8px; padding: 1px 7px; }}
QLabel[status="ok"] {{ color: {GOOD}; }}
QLabel[status="warn"] {{ color: #8A5200; }}
QLabel[status="bad"] {{ color: {BAD}; }}

QPushButton[role="primary"] {{
    background: {ROYAL}; color: {WHITE}; border: none; border-radius: 6px;
    padding: 8px 16px; font-weight: 700; }}
QPushButton[role="primary"]:hover {{ background: {HOVER}; }}
QPushButton[role="primary"]:disabled {{ background: #A9BCD6; color: #EEF3F9; }}
QPushButton[role="secondary"] {{
    background: {WHITE}; color: {ROYAL}; border: 1px solid {ROYAL}; border-radius: 6px; padding: 4px 10px; }}
QPushButton[role="secondary"]:hover {{ background: #EAF1FA; }}
QPushButton[role="secondary"]:disabled {{ color: #9DB3D1; border-color: #C6D4E6; }}

QTableWidget {{ background: {WHITE}; gridline-color: #E3EAF3; border: 1px solid {BORDER};
    selection-background-color: #D6E4F5; selection-color: {TEXT}; }}
QHeaderView::section {{ background: {NAVY}; color: {WHITE}; padding: 4px 6px; border: none;
    border-right: 1px solid #23406A; font-weight: 600; }}
QTableCornerButton::section {{ background: {NAVY}; border: none; }}

QFrame#GdrcNav {{ background: {WHITE}; border-top: 1px solid {BORDER}; }}
QPushButton[role="secondary"]:disabled {{ background: {WHITE}; }}
QFrame#GdrcFooter {{ background: {WHITE}; border-top: 1px solid {BORDER}; }}
QLabel#GdrcCredit {{ color: {NAVY}; }}
QLabel#GdrcStatus {{ color: {MUTED}; }}
QProgressBar {{ border: 1px solid {BORDER}; border-radius: 4px; background: {ICE};
    max-height: 8px; min-height: 8px; }}
QProgressBar::chunk {{ background: {ROYAL}; border-radius: 3px; }}
"""

QSS += f"""
QToolButton[role="secondary"] {{
    background: {WHITE}; color: {ROYAL}; border: 1px solid {ROYAL}; border-radius: 6px; padding: 4px 10px; }}
QToolButton[role="secondary"]:hover {{ background: #EAF1FA; }}
QToolButton[role="secondary"]:disabled {{ color: #9DB3D1; border-color: #C6D4E6; }}
QToolButton[role="secondary"]::menu-indicator {{ image: none; width: 0; }}
"""
