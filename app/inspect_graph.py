
import html
from collections import Counter
from pathlib import Path

import networkx as nx

from navigator import load, Navigator


# ============================================================
# НАСТРОЙКИ
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs"
OUTPUT.mkdir(exist_ok=True)

TARGET_COURSE = "20"


def esc(value):
    return html.escape(str(value))


def wrap_text(value, max_length=42):
    words = str(value).split()
    lines = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()

        if len(candidate) > max_length and current:
            lines.append(current)
            current = word
        else:
            current = candidate

    if current:
        lines.append(current)

    return lines or [""]


def truncate(value, limit=65):
    value = str(value)
    return value if len(value) <= limit else value[:limit - 3] + "..."


# ============================================================
# 1. ВИЗУАЛИЗАЦИЯ ГРАФА ЗАВИСИМОСТЕЙ
# ============================================================

def create_dependency_svg(nav, route):

    graph = nav.dag

    layers = [
        sorted(list(layer), key=lambda x: int(x))
        for layer in nx.topological_generations(graph)
    ]

    # Уменьшаем количество пересечений связей
    for _ in range(5):

        for i in range(1, len(layers)):
            previous = {
                node: index
                for index, node in enumerate(layers[i - 1])
            }

            def predecessor_position(node):
                parents = [
                    p for p in graph.predecessors(node)
                    if p in previous
                ]

                if not parents:
                    return float(int(node))

                return sum(previous[p] for p in parents) / len(parents)

            layers[i].sort(
                key=lambda node: (
                    predecessor_position(node),
                    int(node)
                )
            )

        for i in range(len(layers) - 2, -1, -1):
            following = {
                node: index
                for index, node in enumerate(layers[i + 1])
            }

            def successor_position(node):
                children = [
                    c for c in graph.successors(node)
                    if c in following
                ]

                if not children:
                    return float(int(node))

                return sum(following[c] for c in children) / len(children)

            layers[i].sort(
                key=lambda node: (
                    successor_position(node),
                    int(node)
                )
            )

    width = 1900
    height = 1580
    card_width = 360
    card_height = 78

    max_slots = max(len(layer) for layer in layers)
    vertical_gap = 108
    top = 190

    positions = {}

    for column, layer in enumerate(layers):
        x = 80 + column * 460

        start = top + (
            (max_slots - len(layer)) * vertical_gap / 2
        )

        for index, course_id in enumerate(layer):
            y = start + index * vertical_gap
            positions[course_id] = (x, y)

    route_nodes = set(route["required"]) | {TARGET_COURSE}

    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg"
        width="{width}" height="{height}"
        viewBox="0 0 {width} {height}">''',

        '''<defs>
        <marker id="arrow-blue" markerWidth="10" markerHeight="10"
        refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#64748b"/>
        </marker>

        <marker id="arrow-orange" markerWidth="10" markerHeight="10"
        refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#ea580c"/>
        </marker>
        </defs>''',

        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',

        '<text x="80" y="52" font-size="31" font-weight="bold" fill="#172554">Граф зависимостей учебных дисциплин</text>',

        f'<text x="80" y="87" font-size="17" fill="#64748b">NetworkX · {graph.number_of_nodes()} дисциплин · {graph.number_of_edges()} связей · {len(layers)} уровня подготовки</text>',

        # Легенда
        '<rect x="80" y="112" width="20" height="16" rx="4" fill="#dbeafe" stroke="#2563eb"/>',
        '<text x="110" y="125" font-size="14" fill="#334155">Остальные дисциплины</text>',

        '<rect x="340" y="112" width="20" height="16" rx="4" fill="#ffedd5" stroke="#ea580c"/>',
        '<text x="370" y="125" font-size="14" fill="#334155">Предварительная подготовка</text>',

        '<rect x="700" y="112" width="20" height="16" rx="4" fill="#dcfce7" stroke="#16a34a"/>',
        '<text x="730" y="125" font-size="14" fill="#334155">Целевая дисциплина</text>',

        # Заголовки уровней
    ]

    for i, layer in enumerate(layers):
        x = 80 + i * 460

        parts.append(
            f'<text x="{x}" y="165" font-size="16" '
            f'font-weight="bold" fill="#475569">'
            f'Уровень {i + 1} · {len(layer)} дисциплин</text>'
        )

    # Сначала рисуем связи, затем вершины
    for source, target in graph.edges():

        x1, y1 = positions[source]
        x2, y2 = positions[target]

        start_x = x1 + card_width
        end_x = x2

        curve = max(50, (end_x - start_x) * 0.45)

        highlighted = (
            source in route_nodes and target in route_nodes
        )

        color = "#ea580c" if highlighted else "#94a3b8"
        marker = "arrow-orange" if highlighted else "arrow-blue"
        stroke_width = 3 if highlighted else 1.4
        opacity = 0.95 if highlighted else 0.48

        path = (
            f"M {start_x} {y1} "
            f"C {start_x + curve} {y1}, "
            f"{end_x - curve} {y2}, "
            f"{end_x} {y2}"
        )

        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke_width}" opacity="{opacity}" '
            f'marker-end="url(#{marker})"/>'
        )

    # Рисуем дисциплины
    for course_id, (x, y) in positions.items():

        course = nav.c[course_id]

        if course_id == TARGET_COURSE:
            fill = "#dcfce7"
            stroke = "#16a34a"
        elif course_id in route_nodes:
            fill = "#ffedd5"
            stroke = "#ea580c"
        else:
            fill = "#dbeafe"
            stroke = "#2563eb"

        card_y = y - card_height / 2

        semesters = ", ".join(
            sorted(course["terms"].keys(), key=int)
        )

        lines = wrap_text(course["short"], 42)[:2]

        parts.append(
            f'<g><title>{esc(course["title"])}</title>'
            f'<rect x="{x}" y="{card_y}" '
            f'width="{card_width}" height="{card_height}" '
            f'rx="10" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="2"/>'
        )

        parts.append(
            f'<text x="{x + 13}" y="{card_y + 21}" '
            f'font-size="12" font-weight="bold" fill="#334155">'
            f'ID {esc(course_id)} · {esc(semesters)} семестр</text>'
        )

        for line_index, line in enumerate(lines):
            parts.append(
                f'<text x="{x + 13}" y="{card_y + 43 + line_index * 16}" '
                f'font-size="12.5" fill="#172554">'
                f'{esc(line)}</text>'
            )

        parts.append('</g>')

    parts.append(
        '<text x="80" y="1515" font-size="15" fill="#64748b">'
        'Направление стрелки: от предварительной дисциплины к изучаемой.</text>'
    )

    parts.append('</svg>')

    output_file = OUTPUT / "graph_dependencies.svg"
    output_file.write_text("\n".join(parts), encoding="utf-8")

    return output_file


# ============================================================
# 2. ПОЛНЫЙ ГРАФ ЗНАНИЙ
# ============================================================

def create_knowledge_svg(nav, data):

    graph = nav.graph

    width = 2500
    height = 1580

    # Позиционирование вершин без дополнительных библиотек
    raw_positions = nx.spring_layout(
        graph,
        seed=42,
        k=1.2,
        iterations=250,
        weight=None
    )

    min_x = min(float(p[0]) for p in raw_positions.values())
    max_x = max(float(p[0]) for p in raw_positions.values())
    min_y = min(float(p[1]) for p in raw_positions.values())
    max_y = max(float(p[1]) for p in raw_positions.values())

    positions = {}

    for node, point in raw_positions.items():
        px = float(point[0])
        py = float(point[1])

        x = 80 + (px - min_x) / max(max_x - min_x, 1e-9) * 1460
        y = 160 + (py - min_y) / max(max_y - min_y, 1e-9) * 1300

        positions[node] = (x, y)

    people = sorted(
        node[1] for node in graph.nodes
        if node[0] == "person"
    )

    person_codes = {
        name: f"P{i:02d}"
        for i, name in enumerate(people, 1)
    }

    def alias(node):
        kind, value = node

        if kind == "course":
            return f"C{value}"

        if kind == "person":
            return person_codes[value]

        return "S0"

    styles = {
        "preparation": ("#64748b", 1.7, "arrow-prep", ""),
        "syllabus_author": ("#f59e0b", 1.2, "arrow-author", "6 5"),
        "coursework_supervisor": ("#8b5cf6", 3, "arrow-supervisor", ""),
        "completed": ("#16a34a", 2.5, "arrow-completed", "")
    }

    markers = [
        ("arrow-prep", "#64748b"),
        ("arrow-author", "#f59e0b"),
        ("arrow-supervisor", "#8b5cf6"),
        ("arrow-completed", "#16a34a")
    ]

    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg"
        width="{width}" height="{height}"
        viewBox="0 0 {width} {height}">''',

        '<defs>'
    ]

    for marker_id, color in markers:
        parts.append(
            f'''<marker id="{marker_id}" markerWidth="10"
            markerHeight="10" refX="8" refY="3" orient="auto">
            <path d="M0,0 L0,6 L9,3 z" fill="{color}"/>
            </marker>'''
        )

    parts.extend([
        '</defs>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',

        '<text x="70" y="48" font-size="31" font-weight="bold" fill="#172554">Полный граф знаний академического навигатора</text>',

        f'<text x="70" y="82" font-size="17" fill="#64748b">NetworkX · {graph.number_of_nodes()} вершин · {graph.number_of_edges()} связей</text>',

        '<rect x="70" y="105" width="18" height="18" rx="4" fill="#dbeafe" stroke="#2563eb"/>',
        '<text x="97" y="119" font-size="14" fill="#334155">Дисциплины</text>',

        '<circle cx="260" cy="114" r="9" fill="#ffedd5" stroke="#ea580c"/>',
        '<text x="278" y="119" font-size="14" fill="#334155">Авторы</text>',

        '<circle cx="420" cy="114" r="11" fill="#dcfce7" stroke="#16a34a"/>',
        '<text x="440" y="119" font-size="14" fill="#334155">Студент</text>',

        '<text x="570" y="119" font-size="14" fill="#64748b">Стрелки показывают направление отношений</text>',

        '<rect x="1630" y="140" width="810" height="1390" rx="14" fill="#f8fafc" stroke="#cbd5e1"/>'
    ])

    # Связи
    for source, target, attrs in graph.edges(data=True):

        relation = attrs.get("relation", "preparation")
        color, stroke, marker, dash = styles.get(
            relation, styles["preparation"]
        )

        x1, y1 = positions[source]
        x2, y2 = positions[target]

        dx = x2 - x1
        dy = y2 - y1
        length = max((dx * dx + dy * dy) ** 0.5, 1)

        ux = dx / length
        uy = dy / length

        r1 = 25 if source[0] != "person" else 18
        r2 = 25 if target[0] != "person" else 18

        start_x = x1 + ux * r1
        start_y = y1 + uy * r1
        end_x = x2 - ux * r2
        end_y = y2 - uy * r2

        dash_attr = (
            f'stroke-dasharray="{dash}"'
            if dash else ""
        )

        parts.append(
            f'<line x1="{start_x:.2f}" y1="{start_y:.2f}" '
            f'x2="{end_x:.2f}" y2="{end_y:.2f}" '
            f'stroke="{color}" stroke-width="{stroke}" '
            f'opacity="0.62" {dash_attr} '
            f'marker-end="url(#{marker})"/>'
        )

    # Вершины
    for node in graph.nodes:

        kind, value = node
        x, y = positions[node]

        if kind == "course":
            radius = 25
            fill = "#dbeafe"
            stroke = "#2563eb"
            label = f"C{value}"
            tooltip = nav.c[value]["title"]

        elif kind == "person":
            radius = 18
            fill = "#ffedd5"
            stroke = "#ea580c"
            label = person_codes[value]
            tooltip = value

        else:
            radius = 25
            fill = "#dcfce7"
            stroke = "#16a34a"
            label = "S0"
            tooltip = "Студент"

        parts.append(
            f'<g><title>{esc(tooltip)}</title>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" '
            f'r="{radius}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="2"/>'
            f'<text x="{x:.2f}" y="{y + 4:.2f}" '
            f'text-anchor="middle" font-size="11" '
            f'font-weight="bold" fill="#172554">'
            f'{esc(label)}</text></g>'
        )

    # Справочник дисциплин
    parts.append(
        '<text x="1660" y="175" font-size="19" '
        'font-weight="bold" fill="#172554">Дисциплины</text>'
    )

    courses = sorted(
        data["courses"],
        key=lambda c: int(c["id"])
    )

    for i, course in enumerate(courses):
        y = 207 + i * 24

        parts.append(
            f'<text x="1665" y="{y}" font-size="11.5" fill="#334155">'
            f'<tspan font-weight="bold" fill="#2563eb">'
            f'C{esc(course["id"])}'
            f'</tspan>'
            f'<tspan>  {esc(truncate(course["short"], 67))}</tspan>'
            f'</text>'
        )

    # Справочник авторов
    parts.append(
        '<text x="1660" y="955" font-size="19" '
        'font-weight="bold" fill="#172554">Авторы рабочих программ</text>'
    )

    for i, name in enumerate(people):
        y = 982 + i * 18

        parts.append(
            f'<text x="1665" y="{y}" font-size="11.5" fill="#334155">'
            f'<tspan font-weight="bold" fill="#ea580c">'
            f'{person_codes[name]}'
            f'</tspan>'
            f'<tspan>  {esc(name)}</tspan>'
            f'</text>'
        )

    parts.append(
        '<text x="1660" y="1510" font-size="11" fill="#64748b">'
        'S0 — студент. Связи completed появляются после отметки дисциплины.</text>'
    )

    parts.append('</svg>')

    output_file = OUTPUT / "graph_knowledge.svg"
    output_file.write_text("\n".join(parts), encoding="utf-8")

    return output_file


# ============================================================
# 3. ЭКСПОРТ ГРАФА В GRAPHML
# ============================================================

def export_graphml(graph):

    exported = nx.DiGraph()

    def key(node):
        return f"{node[0]}::{node[1]}"

    for node, attrs in graph.nodes(data=True):
        kind, value = node

        exported.add_node(
            key(node),
            node_type=str(kind),
            original_id=str(value),
            label=str(value)
        )

    for source, target, attrs in graph.edges(data=True):
        exported.add_edge(
            key(source),
            key(target),
            relation=str(attrs.get("relation", ""))
        )

    output_file = OUTPUT / "graph_knowledge.graphml"

    nx.write_graphml(
        exported,
        output_file,
        encoding="utf-8",
        prettyprint=True
    )

    return output_file


# ============================================================
# 4. ФОРМИРОВАНИЕ ТЕКСТОВОГО ОТЧЁТА
# ============================================================

def create_report(nav, route, layers, relation_counts):

    graph = nav.graph
    dag = nav.dag

    lines = [
        "ОТЧЁТ О ПРОВЕРКЕ ГРАФА ЗНАНИЙ",
        "=" * 65,
        "",
        "1. ГРАФ ЗАВИСИМОСТЕЙ ДИСЦИПЛИН",
        f"Количество вершин: {dag.number_of_nodes()}",
        f"Количество связей: {dag.number_of_edges()}",
        f"Ориентированный ациклический граф: {nx.is_directed_acyclic_graph(dag)}",
        "",
        "УРОВНИ ПОДГОТОВКИ:"
    ]

    for i, layer in enumerate(layers, 1):
        names = ", ".join(
            f'{k} — {nav.c[k]["short"]}'
            for k in sorted(layer, key=lambda x: int(x))
        )

        lines.append(f"Уровень {i}: {len(layer)} дисциплин")
        lines.append(names)
        lines.append("")

    lines.extend([
        "2. ПОЛНЫЙ ГРАФ ЗНАНИЙ",
        f"Количество вершин: {graph.number_of_nodes()}",
        f"Количество связей: {graph.number_of_edges()}",
        "",
        "ТИПЫ СВЯЗЕЙ:"
    ])

    relation_names = {
        "preparation": "Предварительная подготовка",
        "syllabus_author": "Автор рабочей программы",
        "coursework_supervisor": "Научное руководство",
        "completed": "Пройденная дисциплина"
    }

    for relation, count in sorted(relation_counts.items()):
        lines.append(
            f"{relation_names.get(relation, relation)}: {count}"
        )

    course = nav.c[TARGET_COURSE]

    lines.extend([
        "",
        "3. ПРИМЕР ПОСТРОЕНИЯ УЧЕБНОГО МАРШРУТА",
        f"Целевая дисциплина: {course['title']}",
        "",
        "НЕПОСРЕДСТВЕННЫЕ ПРЕДШЕСТВУЮЩИЕ ДИСЦИПЛИНЫ:"
    ])

    for course_id in route["direct"]:
        lines.append(
            f'{course_id}: {nav.c[course_id]["title"]}'
        )

    lines.extend([
        "",
        "ТРАНЗИТИВНЫЕ ЗАВИСИМОСТИ:"
    ])

    for course_id in route["indirect"]:
        lines.append(
            f'{course_id}: {nav.c[course_id]["title"]}'
        )

    lines.extend([
        "",
        f"Всего дисциплин для подготовки: {len(route['missing'])}",
        "",
        "Проверка завершена."
    ])

    output_file = OUTPUT / "graph_report.txt"

    output_file.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return output_file


# ============================================================
# 5. ГЛАВНАЯ ПРОВЕРКА
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("              АНАЛИЗ ГРАФА ЗНАНИЙ NETWORKX")
    print("=" * 75)

    data = load()
    nav = Navigator(data)

    graph = nav.graph
    dag = nav.dag

    # Проверка структуры
    layers = [
        list(layer)
        for layer in nx.topological_generations(dag)
    ]

    relation_counts = Counter(
        attrs.get("relation", "unknown")
        for _, _, attrs in graph.edges(data=True)
    )

    print("\n1. ГРАФ ЗАВИСИМОСТЕЙ ДИСЦИПЛИН")
    print("-" * 75)

    print("Тип графа:", type(dag).__name__)
    print("Количество дисциплин:", dag.number_of_nodes())
    print("Количество зависимостей:", dag.number_of_edges())
    print("Граф ациклический:", nx.is_directed_acyclic_graph(dag))

    print("\nРаспределение по уровням подготовки:")

    for i, layer in enumerate(layers, 1):
        print(f"Уровень {i}: {len(layer)} дисциплин")

    print("\n2. ПОЛНЫЙ ГРАФ ЗНАНИЙ")
    print("-" * 75)

    node_counts = Counter(
        kind for kind, _ in graph.nodes
    )

    print("Тип графа:", type(graph).__name__)
    print("Всего вершин:", graph.number_of_nodes())
    print("Всего связей:", graph.number_of_edges())

    print("\nВершины по типам:")

    for kind, count in sorted(node_counts.items()):
        print(f"{kind}: {count}")

    print("\nСвязи по типам:")

    for relation, count in sorted(relation_counts.items()):
        print(f"{relation}: {count}")

    print("\n3. ПОСТРОЕНИЕ УЧЕБНОГО МАРШРУТА")
    print("-" * 75)

    route = nav.route(TARGET_COURSE)

    print("Целевая дисциплина:", nav.c[TARGET_COURSE]["title"])

    print("\nНепосредственные предшественники:")

    for course_id in route["direct"]:
        print(f"- {nav.c[course_id]['short']}")

    print("\nТранзитивные зависимости:")

    for course_id in route["indirect"]:
        print(f"- {nav.c[course_id]['short']}")

    print("\nВсего необходимых дисциплин:", len(route["missing"]))

    print("\n4. СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ")
    print("-" * 75)

    dependency_file = create_dependency_svg(nav, route)
    knowledge_file = create_knowledge_svg(nav, data)
    graphml_file = export_graphml(graph)
    report_file = create_report(
        nav,
        route,
        layers,
        relation_counts
    )

    for file in [
        dependency_file,
        knowledge_file,
        graphml_file,
        report_file
    ]:
        print("Создан:", file)

    print("\n" + "=" * 75)
    print("ПРОВЕРКА ГРАФА ЗНАНИЙ ЗАВЕРШЕНА УСПЕШНО")
    print("=" * 75)


if __name__ == "__main__":
    main()
