"""Short, traceable passages for the optional local model.

Only preparation passages may be offered on the route screen. The model picks
one; it cannot change the path or supply a new prerequisite.
"""


def route_evidence(nav, key):
    course = nav.c[key]
    if not course['url']:
        return []
    direct = course['requirements']
    external = course['external']
    items = []
    def add(source, text, label):
        items.append({'id': source, 'text': text, 'label': label})

    if direct:
        add(key, 'В пункте 2.1 программы «' + course['short'] + '» перечислены: '
            + '; '.join(nav.c[n]['title'] for n in direct) + '.', 'Предметы до курса: ' + nav.short(key))
    if external:
        add(key, 'Пункт 2.1 называет также: ' + '; '.join(external)
            + '. Сопоставить эти названия с позициями плана не удалось.', 'Требования вне плана: '+nav.short(key))
    if not direct and not external:
        add(key, 'В пункте 2.1 программы «' + course['short']
            + '» предварительные дисциплины не перечислены. Это не правило допуска.', 'Список подготовки пуст: '+nav.short(key))
    missing = nav.route(key)['missing']
    # Quote a second source only when it explains an indirect dependency.
    for child in direct:
        previous = [p for p in nav.c[child]['requirements'] if p not in direct and p in missing]
        if previous and nav.c[child]['url']:
            add(child, 'Для дисциплины «' + nav.short(child) + '» её собственная программа (п. 2.1) указывает '
                + '; '.join('«' + nav.c[p]['title'] + '»' for p in previous)
                + '. Поэтому в маршруте есть дополнительный шаг.', 'Промежуточный шаг: '+nav.short(child))
    return items[:8]
