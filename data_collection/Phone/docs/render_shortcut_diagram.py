"""Draw the confirmed Focus Buddy setup without reading credentials or data."""
from __future__ import annotations

import html
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
WIDTH = 1720
MARGIN = 100
INDENT = 64
BG = '#F3F3F8'
INK = '#20232B'
MUTED = '#686E7B'
BLUE = '#087ABD'
PALE_BLUE = '#E7F4FD'
PURPLE = '#6D58AB'
FONT = Path('C:/Windows/Fonts/msyh.ttc')
BOLD = Path('C:/Windows/Fonts/msyhbd.ttc')
MONO = Path('C:/Windows/Fonts/consola.ttf')
OUT = HERE / 'focus_buddy_shortcut_full_20261117'


@lru_cache(maxsize=32)
def font(size=32, bold=False, mono=False):
    path = MONO if mono else BOLD if bold else FONT
    if not path.exists():
        raise RuntimeError(f'Required drawing font is unavailable: {path}')
    return ImageFont.truetype(str(path), size)


class Canvas:
    """Keep a vector source and use the same coordinates for the PNG."""

    def __init__(self):
        self.commands = []

    def rect(self, box, fill, radius=0, stroke=None, width=1):
        self.commands.append(('rect', box, fill, radius, stroke, width))

    def line(self, points, fill, width=2):
        self.commands.append(('line', points, fill, width))

    def text(self, x, top, text, size=32, fill=INK, bold=False, mono=False):
        face = font(size, bold, mono)
        baseline = top + face.getmetrics()[0]
        self.commands.append(('text', x, baseline, text, size, fill, bold, mono))

    def render(self, path, height, *, start=0, end=None, scale=1):
        end = height if end is None else end
        image = Image.new('RGB', (WIDTH, end - start), BG)
        draw = ImageDraw.Draw(image)
        for command in self.commands:
            if command[0] == 'rect':
                _, box, fill, radius, stroke, width = command
                shifted = (box[0], box[1] - start, box[2], box[3] - start)
                draw.rounded_rectangle(shifted, radius, fill, stroke, width)
            elif command[0] == 'line':
                _, points, fill, width = command
                draw.line([(x, y - start) for x, y in points], fill, width, joint='curve')
            else:
                _, x, baseline, text, size, fill, bold, mono = command
                draw.text((x, baseline - start), text, font=font(size, bold, mono),
                          fill=fill, anchor='ls')
        if scale != 1:
            image = image.resize((int(WIDTH * scale), int((end - start) * scale)), Image.Resampling.LANCZOS)
        image.save(path)

    def svg(self, path, height):
        items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}">',
                 '<title>Focus Buddy 完整快捷指令设置图</title>',
                 '<desc>当前已验证设置的示意图，所有密钥均为占位符。</desc>',
                 f'<rect width="100%" height="100%" fill="{BG}"/>']
        for command in self.commands:
            if command[0] == 'rect':
                _, (x1, y1, x2, y2), fill, radius, stroke, width = command
                outline = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ''
                items.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" rx="{radius}" fill="{fill}"{outline}/>')
            elif command[0] == 'line':
                _, points, fill, width = command
                data = ' '.join(f'{x},{y}' for x, y in points)
                items.append(f'<polyline points="{data}" fill="none" stroke="{fill}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>')
            else:
                _, x, baseline, text, size, fill, bold, mono = command
                family = 'Consolas,monospace' if mono else "'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif"
                weight = '700' if bold else '400'
                items.append(f'<text x="{x}" y="{baseline}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}" xml:space="preserve">{html.escape(text)}</text>')
        items.append('</svg>')
        path.write_text('\n'.join(items), encoding='utf-8')


def p(text):
    return ('plain', text)


def v(text):
    return ('variable', text)


def k(text):
    return ('key', text)


def n(text):
    return ('number', str(text))


COLORS = {
    'number': ('#93969E', '#'), 'variable': ('#F49A18', 'x'),
    'loop': ('#90939D', '↻'), 'device': ('#139AD3', '▯'),
    'if': ('#9295A0', '◇'), 'url': ('#168FD0', 'URL'),
    'get': ('#22B86E', '↓'), 'dictionary': ('#F39A20', '≡'),
    'app': ('#7A57E5', '□'), 'name': ('#999999', '名'),
    'text': ('#E4AD0E', 'T'), 'notification': ('#F44F60', '铃'),
    'stop': ('#8B8F98', '■'), 'wait': ('#E5A22D', '时'),
    'run': ('#8659D5', '▶'), 'info': ('#8A91A2', 'i'),
}


def wrap_rich(segments, max_width):
    lines, current, width = [], [], 0
    for kind, text in segments:
        if kind == 'plain':
            for char in text:
                if char == '\n':
                    lines.append(current)
                    current, width = [], 0
                    continue
                amount = font(32).getlength(char)
                if width + amount > max_width and current:
                    lines.append(current)
                    current, width = [], 0
                if current and current[-1][0] == kind:
                    current[-1] = (kind, current[-1][1] + char)
                else:
                    current.append((kind, char))
                width += amount
        else:
            amount = font(29, mono=kind == 'key').getlength(text) + 24
            if current and width + amount > max_width:
                lines.append(current)
                current, width = [], 0
            current.append((kind, text))
            width += amount + 8
    if current:
        lines.append(current)
    return lines


def rich(canvas, x, y, lines):
    for line in lines:
        left = x
        for kind, text in line:
            if kind == 'plain':
                canvas.text(left, y + 4, text)
                left += font(32).getlength(text)
            else:
                mono = kind == 'key'
                width = font(29, mono=mono).getlength(text) + 24
                color, bg = (PURPLE, '#F0ECFA') if mono else (BLUE, PALE_BLUE)
                if kind == 'number':
                    color, bg = '#3E596F', '#ECF0F5'
                canvas.rect((left, y, left + width, y + 46), bg, 12)
                canvas.text(left + 12, y + 4, text, 29, color, mono=mono)
                left += width + 8
        y += 54


def row(kind, depth, content, note='', tag='', body=None, key=''):
    return dict(kind=kind, depth=depth, content=content, note=note, tag=tag, body=body or [], key=key)


STATE_URL = 'http://YOUR_PC_IP:8765/state?key=YOUR_ACCESS_KEY'
OBS_URL = ('http://YOUR_PC_IP:8765/observation?app=[编码App]'
           '&device_locked=false&observation_guard=[采样凭据]&key=YOUR_ACCESS_KEY')

ROWS = [
    row('number', 0, [n(1)], '自动化已确认锁定，日常版初值为 1。', key='initial_one'),
    row('variable', 0, [p('将变量 '), v('已经过锁屏'), p(' 设为 '), v('数字（1）')], '选择第 01 步的数字 1。'),
    row('number', 0, [n(600)], '循环次数；此前临时测试用的 5 已改回 600。'),
    row('loop', 0, [p('重复 '), v('数字（600）'), p(' 次')], '选择第 03 步的数字 600。', tag='循环', key='repeat'),
    row('device', 1, [p('获取 '), v('设备已锁定')], '每轮重新查询一次设备锁定状态。'),
    row('if', 1, [p('如果 '), v('设备已锁定'), p(' 是 '), n(1)], '使用第 05 步的结果。', tag='条件 A', key='if_a'),
    row('number', 2, [n(1)]),
    row('variable', 2, [p('将变量 '), v('已经过锁屏'), p(' 设为 '), v('数字（1）')], '这里选择第 07 步的数字 1。'),
    row('if', 1, [p('否则')], '设备已解锁时进入这里。', tag='条件 A'),
    row('if', 2, [p('如果 '), v('已经过锁屏'), p(' 是 '), n(1)], tag='条件 B', key='if_b'),
    row('url', 3, [p('URL')], 'IP 与 Key 在手机上填写；此图不包含真实密钥。', body=[STATE_URL]),
    row('get', 3, [p('获取 '), v('URL'), p(' 内容')], '方法 GET；输入选择第 11 步的 URL。'),
    row('dictionary', 3, [p('在 '), v('URL 的内容'), p(' 中获取 '), k('observation_guard'), p(' 的值')], '键名手动填写；输入选择第 12 步结果。'),
    row('variable', 3, [p('将变量 '), v('采样凭据'), p(' 设为 '), v('字典值')], '这里的“字典值”来自第 13 步。'),
    row('app', 3, [p('获取 '), v('当前 App')], '取得凭据后，再采样当前 App。'),
    row('name', 3, [p('获取 '), v('当前 App'), p(' 名称')]),
    row('url', 3, [p('URL 编码 '), v('名称')], '输入选择第 16 步的名称；编码一次。'),
    row('variable', 3, [p('将变量 '), v('编码App'), p(' 设为 '), v('URL 编码后的文本')]),
    row('device', 3, [p('获取 '), v('设备已锁定')], '新增的第二次查询：复查采样过程中是否重新锁屏。'),
    row('variable', 3, [p('将变量 '), v('采样后锁定'), p(' 设为 '), v('设备已锁定')], '这里选择第 19 步的结果。'),
    row('if', 3, [p('如果 '), v('采样后锁定'), p(' 是 '), n(0)], '确认此刻未锁定，才发送观测。', tag='条件 C', key='if_c'),
    row('text', 4, [p('文本')], 'URL 视觉换行仅为排版；手机上填写为连续地址。', body=[
        'http://YOUR_PC_IP:8765/observation?app=',
        [('variable', '编码App'), ('code', '&device_locked=false')],
        [('code', '&observation_guard='), ('variable', '采样凭据')],
        '&key=YOUR_ACCESS_KEY',
    ]),
    row('url', 4, [p('URL '), v('文本')], '选择第 22 步的文本。'),
    row('get', 4, [p('获取 '), v('URL'), p(' 内容')], '方法 GET；输入选择第 23 步的新 URL。'),
    row('dictionary', 4, [p('在 '), v('URL 的内容'), p(' 中获取 '), k('applied'), p(' 的值')], '输入选择第 24 步；这是第二个“字典值”。'),
    row('if', 4, [p('如果 '), v('字典值'), p(' 是 '), n(1)], '选第 25 步结果，并将类型设为“数字”；没有 MB 单位。', tag='条件 D', key='if_d'),
    row('notification', 5, [p('显示通知：解锁后 App '), v('名称')], '“解锁后 App”手动输入；名称选择第 16 步结果。'),
    row('stop', 5, [p('停止执行此快捷指令')], '成功出口：整条指令到此结束，末尾的续跑不会执行。', tag='成功停止'),
    row('if', 4, [p('否则')], '留空：本次未应用，继续走到本轮末尾。', tag='条件 D'),
    row('if', 4, [p('结束如果')], tag='条件 D', key='end_d'),
    row('if', 3, [p('否则')], '留空：重新锁定时，本轮不发送观测。', tag='条件 C'),
    row('if', 3, [p('结束如果')], tag='条件 C', key='end_c'),
    row('if', 2, [p('否则')], '留空。', tag='条件 B'),
    row('if', 2, [p('结束如果')], tag='条件 B', key='end_b'),
    row('if', 1, [p('结束如果')], tag='条件 A', key='end_a'),
    row('wait', 1, [p('等待 '), n(1), p(' 秒')], '在重复里面；放在所有“如果”结束之后。', key='wait'),
    row('loop', 0, [p('结束重复')], tag='循环', key='end_repeat'),
    row('run', 0, [p('运行快捷指令 '), v('Focus Buddy')], '选择当前指令自身；后面保持为空。未提前停止时才会续跑。', key='self_run'),
]


def wrap_plain(text, width, size=25, mono=False):
    result, line = [], ''
    face = font(size, mono=mono)
    for char in text:
        if char == '\n' or face.getlength(line + char) > width:
            result.append(line)
            line = '' if char == '\n' else char
        else:
            line += char
    if line:
        result.append(line)
    return result


def plan_row(item, top, number):
    x = MARGIN + item['depth'] * INDENT
    width = WIDTH - MARGIN - x
    content_width = width - 154 - (110 if item['tag'] else 0)
    lines = wrap_rich(item['content'], content_width)
    note_lines = wrap_plain(item['note'], width - 150, 23) if item['note'] else []
    body_lines = []
    for line in item['body']:
        if isinstance(line, str):
            body_lines.extend([[('code', part)] for part in wrap_plain(line, width - 150, 27, True)])
        else:
            body_lines.append(line)
    height = 44 + len(lines) * 54 + len(body_lines) * 50 + len(note_lines) * 36
    if body_lines:
        height += 12
    if note_lines:
        height += 8
    return dict(item=item, top=top, x=x, width=width, height=height,
                lines=lines, notes=note_lines, body=body_lines, number=number)


def draw_row(canvas, plan):
    item, x, y, width, height = (plan['item'], plan['x'], plan['top'], plan['width'], plan['height'])
    fill = '#F8F8FC' if item['kind'] in ('if', 'loop') else '#FFFFFF'
    border = '#B9D9C6' if item['kind'] == 'stop' else '#E1E2EB'
    canvas.rect((x, y + 4, x + width, y + height + 4), '#E7E8EF', 25)
    canvas.rect((x, y, x + width, y + height), fill, 25, border, 2)
    label = f'{plan["number"]:02}' if isinstance(plan['number'], int) else plan['number']
    canvas.text(x - 47, y + 29, label, 21, '#8E92A0')
    icon_color, symbol = COLORS[item['kind']]
    canvas.rect((x + 26, y + 26, x + 84, y + 84), icon_color, 15)
    if item['kind'] == 'run':
        canvas.line([(x + 46, y + 40), (x + 67, y + 55), (x + 46, y + 70), (x + 46, y + 40)], '#FFFFFF', 4)
    elif item['kind'] == 'loop':
        angles = [math.radians(45 + index * 270 / 30) for index in range(31)]
        points = [(x + 55 + 18 * math.cos(angle), y + 55 + 18 * math.sin(angle)) for angle in angles]
        canvas.line(points, '#FFFFFF', 4)
        end_x, end_y = points[-1]
        vx, vy = -math.sin(angles[-1]), math.cos(angles[-1])
        canvas.line([(end_x - 10 * vx - 6 * vy, end_y - 10 * vy + 6 * vx),
                     (end_x, end_y),
                     (end_x - 10 * vx + 6 * vy, end_y - 10 * vy - 6 * vx)], '#FFFFFF', 4)
    else:
        icon_font = 19 if symbol == 'URL' else 34
        symbol_width = font(icon_font, True).getlength(symbol)
        canvas.text(x + 55 - symbol_width / 2, y + 29, symbol, icon_font, '#FFFFFF', True)
    rich(canvas, x + 108, y + 24, plan['lines'])
    body_y = y + 24 + len(plan['lines']) * 54 + 10
    for line in plan['body']:
        left = x + 108
        for kind, text in line:
            if kind == 'variable':
                chip_width = font(27).getlength(text) + 24
                canvas.rect((left, body_y, left + chip_width, body_y + 42), PALE_BLUE, 10)
                canvas.text(left + 12, body_y + 2, text, 27, BLUE)
                left += chip_width + 8
            else:
                canvas.text(left, body_y + 2, text, 27, '#3A495B', mono=True)
                left += font(27, mono=True).getlength(text)
        body_y += 50
    note_y = body_y + 6 if plan['body'] else y + 24 + len(plan['lines']) * 54 + 8
    for note in plan['notes']:
        canvas.text(x + 108, note_y, note, 23, '#407E58' if item['kind'] == 'stop' else MUTED)
        note_y += 36
    if item['tag']:
        tag_width = font(21).getlength(item['tag']) + 22
        tag_x = x + width - tag_width - 18
        tag_color = '#27744A' if item['kind'] == 'stop' else PURPLE
        tag_fill = '#E4F4E9' if item['kind'] == 'stop' else '#EEEAF8'
        canvas.rect((tag_x, y + 17, tag_x + tag_width, y + 53), tag_fill, 9)
        canvas.text(tag_x + 11, y + 19, item['tag'], 21, tag_color)


def build():
    canvas = Canvas()
    canvas.text(MARGIN, 55, 'Focus Buddy', 78, bold=True)
    canvas.text(MARGIN, 165, '完整快捷指令设置图', 46, bold=True)
    canvas.text(MARGIN, 235, '锁屏后解锁恢复 App · 当前已确认配置记录 · 2026-11-17', 27, MUTED)
    canvas.rect((MARGIN, 300, WIDTH - MARGIN, 535), '#FFFFFF', 25, '#DFE2ED', 2)
    canvas.text(MARGIN + 30, 320, '这是设置示意图，方便保存与放大；不是手机长截图。', 29, bold=True)
    canvas.text(MARGIN + 30, 376, '蓝色圆角块：参数 / 变量    紫色键名：手动输入    A–D：条件配对标记', 25, MUTED)
    canvas.text(MARGIN + 30, 422, '图中 IP / Key 使用占位符；在手机中填入你自己的值，切勿公开真实 Key。', 25, MUTED)
    canvas.text(MARGIN + 30, 468, '已验证：本机短锁屏自动补报。待验证：长时间后台与整夜稳定性。', 25, MUTED)

    canvas.text(MARGIN, 586, '入口：原“已关闭”自动化的末尾', 37, bold=True)
    canvas.text(MARGIN, 646, '下面是原有请求完成后追加的部分；锁定结果取原请求使用的那一次查询。', 25, MUTED)
    trigger = [
        row('info', 0, [p('原关闭事件已发送，原有分支已结束')]),
        row('if', 0, [p('如果 '), v('设备已锁定'), p(' 是 '), n(1)], '选择原关闭请求使用的那一次查询结果。'),
        row('run', 1, [p('运行快捷指令 '), v('Focus Buddy')]),
        row('if', 0, [p('结束如果')]),
    ]
    y = 704
    trigger_plans = []
    for index, item in enumerate(trigger, 1):
        plan = plan_row(item, y, f'T{index}')
        trigger_plans.append(plan)
        y += plan['height'] + 18
    rail_x = MARGIN + 30
    canvas.line([(rail_x, trigger_plans[1]['top'] + 50), (rail_x, trigger_plans[-1]['top'] + 50)], '#C9C0DF', 4)
    for plan in trigger_plans:
        draw_row(canvas, plan)
    y += 42
    canvas.text(MARGIN, y, '辅助快捷指令：Focus Buddy 的全部动作', 37, bold=True)
    canvas.text(MARGIN, y + 64, '缩进表示所在分支；动作顺序从上到下。数字编号仅供本图定位。', 25, MUTED)
    y += 132
    main_start = y
    plans = []
    for index, item in enumerate(ROWS, 1):
        plan = plan_row(item, y, index)
        plans.append(plan)
        y += plan['height'] + 18
    anchors = {plan['item']['key']: plan for plan in plans if plan['item']['key']}
    for first, last, color in [('repeat', 'end_repeat', '#B6BDD5'), ('if_a', 'end_a', '#C6BDD9'),
                               ('if_b', 'end_b', '#C4BDD6'), ('if_c', 'end_c', '#B7CAD8'),
                               ('if_d', 'end_d', '#B8D0C3')]:
        a, b = anchors[first], anchors[last]
        x = a['x'] + 30
        canvas.line([(x, a['top'] + 60), (x, b['top'] + 60)], color, 4)
    for plan in plans:
        draw_row(canvas, plan)

    footer_top = y + 30
    canvas.rect((MARGIN, footer_top, WIDTH - MARGIN, footer_top + 530), '#FFFFFF', 25, '#DFE2ED', 2)
    canvas.text(MARGIN + 30, footer_top + 24, '保存这 4 个位置，之后照图核对', 34, bold=True)
    notes = [
        '1. 第 13 步读取 guard；第 25 步读取 applied。两个输出虽同名，不能选错来源。',
        '2. 第 26 步比较“字典值”的数字本身是否为 1；不要选择“文件大小 1 MB”。',
        '3. 第 28 步成功停止：整条指令结束；第 38 步不会执行。',
        '4. 第 36 步等待在循环里；第 38 步自调用在“结束重复”外面，之后保持为空。',
        'URL 因图宽自动折行，实际填写时是一条连续地址；蓝色块需要插入变量。',
        '此图记录当前已确认版本；空 App 名称、快速重锁和长期后台仍需进一步验证。',
    ]
    foot_y = footer_top + 91
    for note in notes:
        for line in wrap_plain(note, WIDTH - 2 * MARGIN - 60, 25):
            canvas.text(MARGIN + 30, foot_y, line, 25, MUTED)
            foot_y += 39
        foot_y += 12
    height = max(footer_top + 580, foot_y + 45)
    HERE.mkdir(parents=True, exist_ok=True)
    canvas.render(OUT.with_suffix('.png'), height)
    canvas.svg(OUT.with_suffix('.svg'), height)
    manifest = {'title': 'Focus Buddy', 'date': '2026-11-17', 'width': WIDTH, 'height': height,
                'state_url_template': STATE_URL, 'observation_url_template': OBS_URL,
                'main_action_count': len(ROWS), 'rows': ROWS}
    OUT.with_suffix('.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    previews = HERE.parents[2] / 'tmp' / 'phone_shortcut_diagram'
    previews.mkdir(parents=True, exist_ok=True)
    # Render each verification view from vector commands, keeping original text crisp.
    for index, (start, end) in enumerate([(0, main_start + 580),
                                         (anchors['if_b']['top'] - 20, anchors['if_c']['top'] + 160),
                                         (anchors['if_c']['top'] - 20, anchors['end_d']['top'] + 130),
                                         (anchors['end_c']['top'] - 10, height)], 1):
        canvas.render(previews / f'view_{index}.png', height, start=max(0, start), end=min(height, end))
    print(json.dumps({'png': str(OUT.with_suffix('.png')), 'svg': str(OUT.with_suffix('.svg')),
                      'dimensions': [WIDTH, height], 'actions': len(ROWS),
                      'previews': str(previews)}, ensure_ascii=False))


if __name__ == '__main__':
    build()
