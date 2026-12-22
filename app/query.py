"""Обработка вопросов по каталогу; сходство текста не подтверждает правила допуска."""
import re
from difflib import SequenceMatcher
import networkx as nx
from navigator import workload

ALIASES = {
 "20":r"машин\w* обуч\w*|анализ\w* данных|ml|тадимо|rag|llm|кластеризац\w*|нейросет\w*",
 "7":r"баз\w* данных|хранилищ\w* данных|postgres\w*|sql|dbeaver|бд",
 "25":r"экономик\w*(?: ис| информац\w* систем\w*)?",
 "26":r"педагогическ\w* практик\w*|педпрактик\w*",
 "27":r"преддипломн\w* практик\w*",
 "28":r"производственн\w* практик\w*",
 "16":r"управлен\w* эффективност\w*|стратег\w* развития бизнеса",
 "17":r"многокритериальн\w*|математическ\w* метод\w*",
 "10":r"организаци\w* (?:и технологи\w* )?научн\w* исследован\w*",
 "5":r"методологи\w* моделирован\w*",
 "8":r"моделирован\w* и анализ\w* (?:бизнес-)?процесс\w*",
 "15":r"системно-архитектурн\w*|архитектур\w* систем\w*",
 "6":r"(?:ит|it)[ -]проект\w*", "11":r"проектно-продуктов\w*",
 "3":r"бизнес-аналитик\w*", "4":r"контроллинг\w*",
 "9":r"научн\w* семинар\w*", "12":r"процессно-сервисн\w*|ит-услуг\w*",
 "13":r"rpa|роботизац\w*","18":r"цифрового бизнеса|электронн\w* коммерц\w*",
 "19":r"(?:ит|it)[ -]аудит\w*", "21":r"инновационн\w* проект\w*",
 "22":r"информационн\w* безопасност\w*", "23":r"bpm|исполнени\w* (?:бизнес-)?процесс\w*",
 "24":r"scm|материалопоток\w*|цеп\w* поставок","29":r"нир|научно-исследовательск\w* работ\w*",
 "30":r"защит\w* вкр", "14":r"русск\w* язык\w*"}
def clean(s):
    return " ".join(s.lower().replace("ё","е").replace("–", "-").split())

def mentions(nav,q):
    # Полное название имеет приоритет перед совпадающим псевдонимом.
    exact=[]
    for key,course in nav.c.items():
        for label in {clean(course["title"]),clean(course["short"])}:
            for m in re.finditer(r"(?<!\w)"+re.escape(label)+r"(?!\w)",q):
                exact.append((m.start(),m.end(),key))
    chosen=[]
    for start,end,key in sorted(exact,key=lambda x:(-(x[1]-x[0]),x[0],nav.c[x[2]]["optional"],int(x[2]))):
        if not any(start<b and a<end for a,b,_ in chosen):
            chosen.append((start,end,key))
    for key,pattern in ALIASES.items():
        for m in re.finditer(r"\b(?:"+pattern+r")\b",q):
            if not any(m.start()<b and a<m.end() for a,b,_ in chosen):
                chosen.append((m.start(),m.end(),key))
    return sorted(chosen)


def identify(nav,q):
    keys=list(dict.fromkeys(key for _,_,key in mentions(nav,q)))
    if re.search(r"\bиностранн\w*\s+язык\w*",q) and set(keys) <= {"1","2"}:
        if re.search(r"сравн|отлич|разниц|основн\w*\s+и\s+факультатив", q):
            return ["2", "1"]
        optional = "факультатив" in q and not re.search(r"(?:без|не)\s+факультатив", q)
        return ["1" if optional else "2"]
    return keys


def relation_direction(nav,q,keys):
    refs={}
    for start,end,key in mentions(nav,q):
        refs.setdefault(key,(start,end))
    if not all(key in refs for key in keys):
        return None
    a,b=keys
    left,right=refs[a],refs[b]
    between=q[left[1]:right[0]]
    first=q[:left[0]]
    if re.search(r"\bпосле\s+(?:(?:изучения|прохождения|курса|дисциплины|предмета)\s+)?$",first):
        return a,b
    if re.search(r"\b(?:перед|для|до)\s+(?:(?:изучения|начала|курса|дисциплины|предмета)\s+)?$",first):
        return b,a
    if re.search(r"\bбез\s+(?:(?:изучения|прохождения|курса|дисциплины|предмета)\s+)?$",first):
        return a,b
    if re.search(r"\b(?:перед|для|до|чтобы|затем)\b|\bпредшеству\w*",between):
        return a,b
    if re.search(r"\b(?:после|без)\b|\bесли\b.*\bне\b|\bтребует\b|\bпредполагает\b|\bзависит от\b",between):
        return b,a
    # В вопросе «для A нужен B» целевая дисциплина стоит после предлога.
    # При неясном направлении связи отрицательный ответ не выдаётся.
    return None


def period_references(q, label, maximum):
    """Распознаёт цифровые, римские и словесные обозначения курса или семестра."""
    ordinal = r"(?:[1-4](?:(?:\s*-\s*)?(?:й|м|ом|го|ый|ой|ий))?|перв\w*|втор\w*|трет\w*|четверт\w*|iv|iii|ii|i)"
    q = q.translate(str.maketrans({"ⅰ":"i","ⅱ":"ii","ⅲ":"iii","ⅳ":"iv","Ⅰ":"I","Ⅱ":"II","Ⅲ":"III","Ⅳ":"IV"}))
    refs = []
    pattern = r"\b(" + ordinal + r")\s+(?:" + label + r")\b|\b(?:" + label + r")\s+(" + ordinal + r")\b"
    for m in re.finditer(pattern, q, re.IGNORECASE):
        refs.append(m[1] or m[2])
    # Общее слово «семестр» может относиться к двум числам.
    shared = r"\b(" + ordinal + r")\s*(?:и|или|,|-)\s*(" + ordinal + r")\s+(?:" + label + r")\b"
    for m in re.finditer(shared, q, re.IGNORECASE):
        refs.extend((m[1], m[2]))
    values = []
    for ref in refs:
        ref = ref.lower().replace("ё","е")
        if ref[0].isdigit():
            value = int(ref[0])
        elif ref in {"i","ii","iii","iv"}:
            value = {"i":1,"ii":2,"iii":3,"iv":4}[ref]
        else:
            value = {"пер":1,"вто":2,"тре":3,"чет":4}.get(ref[:3])
        if value and value <= maximum and str(value) not in values:
            values.append(str(value))
    return values

def period_reference(q, label, maximum):
    values = period_references(q, label, maximum)
    return values[0] if values else None

def semester_reference(q):
    return period_reference(q,"семестр(?:а|е|у|ом|ы|ов|ах)?",4)


def semester_totals(nav,keys,n,include_optional=False):
    counted=set()
    credits=count=0
    for key in keys:
        row=nav.c[key]
        token=("choice",row["choice"]) if row["choice"] else ("course",key)
        if token in counted or (row["optional"] and not include_optional):
            continue
        counted.add(token)
        credits+=row["terms"][n][0]
        count+=1
    return credits,count

# Исправляются только опечатки в словах о нагрузке, без подстановки дисциплины или числа.
_WORKLOAD_SPELLINGS = {
    "сколько": ("сколько", "сколко", "скока", "сколк", "сколька", "сколлько"),
    "часов": ("часов", "часав", "часоф", "часо", "часы", "часа", "час"),
    "курсе": ("курси", "курсс", "курцсе"),
    "семестре": ("семестир", "семестри", "семесторе", "сместре"),
    "первом": ("первом", "провом", "пером", "первам", "первм", "перовом", "перввом"),
    "втором": ("втором", "втром", "вторм", "вторам"),
    "третьем": ("третьем", "третем", "третим"),
    "четвертом": ("четвертом", "четвртом", "четвертам"),
    "экзамен": ("экзамин", "экзмен", "экзамн"),
    "зачет": ("зачот", "зочет", "зачт", "защет"),
    "экзаменов": ("экзаминов", "экзменов"),
    "зачетов": ("зачотов", "зочетов"),
}

def workload_question(q):
    replacements = {
        variant: canonical
        for canonical, variants in _WORKLOAD_SPELLINGS.items()
        for variant in variants
    }
    return re.sub(r"\b\w+\b", lambda m: replacements.get(m[0], m[0]), q)

def year_reference(q):
    return period_reference(q,"(?:курс(?:е|а|у|ом)?|год(?:у|а|ом|е)?)",2)

def both_years_reference(q):
    return bool(re.search(
        r"\b(?:по\s+курсам|по\s+годам|за\s+два\s+года|оба\s+курса|обоих\s+курсах|за\s+2\s+года)\b"
        r"|\b(?:[12](?:-?[йм])?|перв\w*|втор\w*|ii|i)(?:\s+курс\w*)?\s+и\s+(?:на\s+)?(?:[12](?:-?[йм])?|перв\w*|втор\w*|ii|i)\s+курс"
        r"|\b(?:1\s*-\s*2|i\s*-\s*ii)\s+курс", q))


def facultative_scope(q):
    if re.search(r"без\s+факультатив|(?:не\s+учитывая|не\s+включая)\s+факультатив", q):
        return "exclude"
    if re.search(r"\b(?:с|вместе с|включая|учитывая|с учетом|с учётом|плюс)\s+факультатив", q):
        return "include"
    return "only" if "факультатив" in q else "exclude"

def workload_totals(nav, terms, optional_scope):
    total = 0
    for term in terms:
        rows = nav.semester(term)
        if optional_scope == "only":
            rows = [k for k in rows if nav.c[k]["optional"]]
        total += semester_totals(nav, rows, term, include_optional=optional_scope != "exclude")[0]
    return total

def workload_text(credits):
    hours = f"{credits * 36:,}".replace(",", " ")
    return f"{credits} з. е., {hours} академических часов"

def workload_answer(nav, q, term, year):
    optional_scope = facultative_scope(q)
    tail = {
        "exclude": "без факультативов",
        "include": "с факультативами",
        "only": "только факультативы",
    }[optional_scope]
    if term:
        terms = [term]
        label = f"{term}-й семестр"
        mode = "term" + term
    elif year:
        terms = ["1", "2"] if year == "1" else ["3", "4"]
        label = f"{year}-й курс"
        mode = "total" + year
    else:
        first = workload_totals(nav, ["1", "2"], optional_scope)
        second = workload_totals(nav, ["3", "4"], optional_scope)
        return (f"За всю программу ({tail}): {workload_text(first + second)}. "
                f"1-й курс: {workload_text(first)}; 2-й курс: {workload_text(second)}.", [], "total")
    credits = workload_totals(nav, terms, optional_scope)
    keys = nav.semester(term) if term else []
    if term and optional_scope == "only":
        keys = [k for k in keys if nav.c[k]["optional"]]
    elif term and optional_scope == "exclude":
        keys = [k for k in keys if not nav.c[k]["optional"]]
    return f"{label} ({tail}): {workload_text(credits)}.", keys, mode

def control_kind(q):
    if re.search(r"\b(?:форм\w*\s+контрол\w*|аттестац\w*|что\s+сдавать|что\s+сдаем)\b", q):
        return "all"
    exam = bool(re.search(r"\bэкзам\w*\b", q))
    credit = bool(re.search(r"\bзачет(?:ы|ов|а|ом|ами|ах|у)?\b", q))
    coursework = bool(re.search(r"\bкурсов\w*\s+работ\w*\b", q))
    if sum((exam, credit, coursework)) > 1:
        return "all"
    if exam:
        return "exam"
    if credit:
        if re.search(r"с\s+оценк|дифференцир", q):
            return "graded"
        if re.search(r"без\s+оценк|обычн", q):
            return "pass"
        return "credit"
    if coursework:
        return "coursework"
    return None

def control_matches(control, kind):
    control = clean(control)
    return {
        "exam": "экзамен" in control,
        "credit": "зачет" in control,
        "graded": "зачет с оценкой" in control,
        "pass": control == "зачет",
        "coursework": "курсовая работа" in control,
        "thesis": "защита вкр" in control,
        "all": True,
    }[kind]

def control_answer(nav, q, term, year, kind):
    optional_scope = facultative_scope(q)
    terms = [term] if term else (["1", "2"] if year == "1" else
            ["3", "4"] if year == "2" else ["1", "2", "3", "4"])
    mode = "term"+term if term else "total"+year if year else "total"
    scope = f"{term}-й семестр" if term else f"{year}-й курс" if year else "Вся программа"
    optional_label = {
        "exclude":"без факультативов", "include":"с факультативами",
        "only":"только факультативы",
    }[optional_scope]
    labels = {"exam":"экзамены", "credit":"зачёты (включая зачёты с оценкой)",
              "graded":"зачёты с оценкой", "pass":"зачёты без оценки",
              "coursework":"курсовые работы", "thesis":"защита ВКР"}
    groups_by_term = {}
    keys = []
    for n in terms:
        groups = {}
        for k in nav.semester(n):
            row = nav.c[k]
            if ((row["optional"] and optional_scope == "exclude") or
                    (not row["optional"] and optional_scope == "only")):
                continue
            if not control_matches(row["terms"][n][1], kind):
                continue
            token = ("choice", row["choice"]) if row["choice"] else ("course", k)
            groups.setdefault(token, []).append(k)
            keys.append(k)
        groups_by_term[n] = list(groups.values())
    if kind == "all":
        summaries = []
        combined = {k:0 for k in ("exam","pass","graded","coursework","thesis")}
        for n, groups in groups_by_term.items():
            counts = {k:0 for k in combined}
            for group in groups:
                value = nav.c[group[0]]["terms"][n][1]
                for category in counts:
                    counts[category] += int(control_matches(value, category))
                    combined[category] += int(control_matches(value, category))
            summaries.append(f"{n} семестр: " + ", ".join(f"{labels[k]} — {v}" for k,v in counts.items() if v))
        totals = ", ".join(f"{labels[k]} — {v}" for k,v in combined.items())
        msg = f"{scope} ({optional_label}): {totals}. " + "; ".join(summaries) + "."
    else:
        count = sum(len(groups) for groups in groups_by_term.values())
        details = []
        for n,groups in groups_by_term.items():
            detail = f"{n} семестр — {len(groups)}"
            if groups and not re.search(r"\bсколько\b", q):
                detail += ": " + "; ".join(" или ".join(nav.short(k) for k in group) for group in groups)
            details.append(detail)
        msg = f"{scope} ({optional_label}), {labels[kind]}: {count}. " + ". ".join(details) + "."
    return msg + " В каждой паре по выбору учитывается один вариант.", keys if term else [], mode

def fuzzy_course(nav, q, hits):
    """Ответ о параметрах курса требует совпадения поиска и слов названия."""
    if len(hits) < 1:
        return None
    h = hits[0]
    if h["id"] not in nav.c or h["score"] < .20 or (
            len(hits) > 1 and h["score"] - hits[1]["score"] < .055):
        return None
    if not re.search(r"\b(?:часов|экзам\w*|зачет\w*|семестр\w*|контрол\w*|кредит\w*|когда|сколько|подготов\w*|пререквизит\w*|повтор\w*|перед|пройти)\b", q):
        return None
    words = re.findall(r"[^\W_]+", q)
    ignore = r"(?:сколько|часов|экзам\w*|зачет\w*|семестр\w*|курс\w*|дисциплин\w*|предмет\w*|контрол\w*|форм\w*|кредит\w*|единиц\w*|како\w*|кака\w*|каки\w*|когда|нуж\w*|подготов\w*|пререквизит\w*|повтор\w*|пройти|изуч\w*|перед|перв\w*|втор\w*|трет\w*|четверт\w*|какова|объем|нагрузк\w*|факультатив\w*|программ\w*|магистратур\w*|учебн\w*|план\w*|всего|учетом|включая|учитывая|относит\w*)"
    subject = [w for w in words if len(w)>=4 and not re.fullmatch(ignore,w)]
    if not subject or len(subject)>8:
        return None
    c = nav.c[h["id"]]
    labels = re.findall(r"[^\W_]+", clean(c["title"]+" "+c["short"]))
    matches = [max((SequenceMatcher(None, w, t).ratio() for t in labels), default=0) for w in subject]
    if len(subject) == 1:
        if len(subject[0]) >= 8 and matches[0] >= .91 and h["score"] >= .32:
            return h["id"]
    elif min(matches) >= .64 and sum(matches)/len(matches) >= .80:
        return h["id"]
    return None

def title_matches(nav,q):
    """Короткий запрос сопоставляется с началом названия, а не только с оценкой сходства."""
    literal=q.strip(" .?!:;")
    exact=[k for k,c in nav.c.items() if literal in {clean(c["title"]),clean(c["short"])}]
    if len(exact) > 1:
        primary = [k for k in exact if not nav.c[k]["optional"]]
        if len(primary) == 1 and literal == clean(nav.c[primary[0]]["title"]):
            return primary
    if exact:return exact
    words=re.findall(r"[^\W_]+",q)
    if not 1<=len(words)<=3 or not any(len(word)>=4 for word in words):
        return []
    def contains(title):
        tokens=re.findall(r"[^\W_]+",clean(title))
        return all(any(token.startswith(word) for token in tokens) for word in words)
    return [k for k,c in nav.c.items() if contains(c["title"]) or contains(c["short"])]


def suggest_titles(nav,q):
    """Близкие названия предлагаются для уточнения подготовки, без автоматического выбора."""
    preparation=bool(re.search(r"\b(?:нужно|подготов\w*|пройти|проход\w*|повтор\w*|изуч\w*)\b",q))
    tail=re.search(r"\b(?:перед|для|к)\s+([^?!;]+)$",q.rstrip("?!; ")) if preparation else None
    target=tail[1] if tail else q
    words=re.findall(r"[^\W_]+",target)
    if tail:
        words=[w for w in words if w not in {"курсом","курсу","предметом","дисциплиной","дисциплине"}]
    # Без явного контекста предлагаются только очень близкие названия.
    token_threshold, mean_threshold=(.65,.72) if tail else (.82,.86)
    if not 2<=len(words)<=3 or any(len(w)<4 for w in words):
        return []
    scores={}
    for key,course in nav.c.items():
        for title in (course["title"],course["short"]):
            tokens=re.findall(r"[^\W_]+",clean(title))
            for i in range(len(tokens)-len(words)+1):
                pairs=list(zip(words,tokens[i:i+len(words)]))
                if not any(a[:(3 if tail else 4)]==b[:(3 if tail else 4)] for a,b in pairs):
                    continue
                ratios=[SequenceMatcher(None,a,b).ratio() for a,b in pairs]
                mean=sum(ratios)/len(ratios)
                if min(ratios)>=token_threshold and mean>=mean_threshold:
                    scores[key]=max(scores.get(key,0),mean)
    return sorted(scores,key=lambda key:(-scores[key],int(key)))[:3]


def course_card(nav, key, *, terms=None, preparation=True):
    """Название, общая нагрузка и контроль без суммирования одноимённых курсов."""
    row = nav.c[key]
    periods = sorted((n for n in row["terms"] if terms is None or n in terms), key=int)
    title = row["title"] + (" (факультатив)" if row["optional"] else "")
    lines = [title]
    if len(periods) > 1:
        total = sum(row["terms"][n][0] for n in periods)
        lines.append(f"Всего: {36 * total} ч. ({total} з. е.).")
    for n in periods:
        credits, control = row["terms"][n]
        lines.append(f"{n}-й семестр: {36 * credits} ч. ({credits} з. е.), {control}.")
    if preparation and row["url"] and not row["requirements"] and not row["external"]:
        lines.append("В рабочей программе нет требований к предварительной подготовке.")
    if preparation and key in nav.done:
        lines.append("В зачётке дисциплина отмечена как пройденная.")
    if key == "2":
        lines.append("Факультатив по иностранному языку учитывается отдельно.")
    return "\n".join(lines)


def answer(nav,question,hits,selected=None):
    q=clean(question)
    workload_q=workload_question(q)
    term=semester_reference(q) or semester_reference(workload_q)
    both_years=both_years_reference(workload_q)
    year=None if both_years else year_reference(workload_q)
    def result(text,keys=(),mode="info"):
        return dict(text=text,keys=list(keys),mode=mode)
    if not q:return result("Введите вопрос или выберите дисциплину.")
    if not selected:
        terms = period_references(workload_q, "семестр(?:а|е|у|ом|ы|ов|ах)?", 4)
        if len(terms) > 1:
            listed = ", ".join(sorted(terms, key=int))
            return result(f"В вопросе указано несколько семестров ({listed}). Уточните один семестр или задайте вопрос по курсу целиком.", [], "no_match")
    if not selected and re.search(r"расписан|аудитор|во сколько|сколько стоит|телефон|погод|стипенди|мест в групп|дедлайн",q):
        return result("В учебном плане и программах таких сведений нет.")
    if not selected and re.search(r"python|питон\w*|pyton",q):
        targets=identify(nav,q)
        if targets == ["20"]:
            return result("Python отдельно не указан в списке подготовки к машинному обучению. В пункте 2.1 названы четыре дисциплины.",["20"],"route")
        if len(targets)==1:
            k=targets[0]
            if not nav.c[k]["url"]:
                return result("Отдельного курса Python в плане нет. Для этой дисциплины у нас нет программы: подтвердить требования нельзя.",[k],"route")
            return result("В разделе 2.1 программы «"+nav.short(k)+"» Python отдельно не указан. Это не значит, что навык не пригодится.",[k],"route")
        return result("В плане нет отдельного курса Python. Уточните, к какой дисциплине вы готовитесь: требования у них разные.",[],"clarify_python")
    if not selected and re.search(r"\bjoin\b",q):
        return result("В проверенных карточках JOIN отдельно не упоминается. SQL есть в курсе «Базы и хранилища данных»; содержание конкретного занятия лучше сверить с программой.",["7"])
    if not selected and ("moodle" in q or "мудл" in q or "модл" in q) and re.search("производственн|практик",q):
        return result("По учебному плану производственная практика во втором семестре. На предоставленном экране Moodle она видна осенью: это не меняет семестр в плане. Точные даты практики уточните у руководителя.",["28"])
    if not selected and re.search("какие.*практик|список практик",q) and "семестр" not in q:
        return result("В плане три практики.",["28","26","27"],"list")
    detected = identify(nav,q) if not selected else []
    fuzzy = fuzzy_course(nav,workload_q,hits) if not selected and not detected else None
    if not selected and not detected and not fuzzy:
        asks_volume = re.search(r"\b(?:сколько|объем|нагрузк\w*|трудоемкост\w*)\b", workload_q)
        volume_unit = re.search(r"\b(?:часов|зачетн\w*|кредит\w*)\b|з\.\s?е\b|(?:^|\s)ч\.", workload_q)
        unrestricted = not re.search(r"по выбору|на выбор|экзам|практик|курсов\w*\s+работ|зачет(?:ы|ов|а|ом|ами|ах|у)\b", q)
        kind=control_kind(workload_q)
        if kind and not volume_unit and (term or year or both_years or re.search(r"всего|программ|магистратур|в (?:учебном )?плане|по курсам|по годам|за два года", workload_q) or re.fullmatch(r"(?:сколько|какие) (?:экзаменов|экзамены|зачетов|зачеты)[?! .]*",workload_q)):
            if not re.search(r"по выбору|на выбор|практик",q):
                return result(*control_answer(nav,workload_q,term,year,kind))
        # В вопросе о нагрузке требуется однозначно определить период.
        if asks_volume and (volume_unit or re.search(r"\b(?:объем|нагрузк\w*|трудоемкост\w*)\b", workload_q)) and unrestricted:
            if term or year or both_years or re.search(r"всего|программ|магистратур|в (?:учебном )?плане|за все время", workload_q):
                return result(*workload_answer(nav, workload_q, term, None if both_years else year))
            if re.search(r"\b(?:курс\w*|семестр\w*|год\w*)\b",workload_q):
                return result("Уточните, за какой период нужна нагрузка: 1-й или 2-й курс, конкретный семестр или вся программа.", [], "no_match")
    title_keys=title_matches(nav,q) if not selected else []
    if len(title_keys)>1:
        return result("В плане есть несколько совпадений. Выберите курс, к которому вы готовитесь.",title_keys,"list")
    keys=[selected] if selected else title_keys or detected or ([fuzzy] if fuzzy else [])
    if not keys:
        if term:
            n=term
            rows=nav.semester(n)
            label=None
            facultative="факультатив" in q and "без факультатив" not in q
            if facultative:
                rows=[k for k in rows if nav.c[k]["optional"]]
                label="факультативы"
            if "по выбору" in q or "на выбор" in q:
                rows=[k for k in rows if nav.c[k]["choice"]]
                label="дисциплины по выбору"
            if "экзам" in q:
                rows=[k for k in rows if "экзам" in nav.c[k]["terms"][n][1]]
                label="экзамены"
            elif re.search(r"\bзачет(?:ы|ов|а|ом|ами|ах|у)?\b",q):
                rows=[k for k in rows if "зачёт" in nav.c[k]["terms"][n][1]]
                label="зачёты"
            if "практик" in q:
                rows=[k for k in rows if k in {"26","27","28"}]
                label=label or "практики"
            if "курсов" in q and "работ" in q:
                rows=[k for k in rows if k=="20"]
                label=label or "курсовые работы"
            if not rows:
                return result("Таких записей в этом семестре нет.",[],"term"+n)
            credits,count=semester_totals(nav,rows,n,include_optional=facultative)
            scope=f"{n} семестр" + (f", {label}" if label else "")
            if "сколько" in q and re.search(r"зачетн|кредит|з\.\s?е|часов",q):
                tail="" if facultative else " без факультативов"
                return result(f"{scope}: {credits} з. е., {credits*36} академических часов{tail}.",rows,"term"+n)
            if "сколько" in q and (label or re.search(r"предмет|дисциплин|курс",q)):
                return result(f"{scope}: {count}. Дисциплины по выбору учитываются по одной из пары.",rows,"term"+n)
            msg=f"{scope.capitalize()}. В каждой паре по выбору изучают один предмет." if any(nav.c[k]["choice"] for k in rows) else f"{scope.capitalize()}."
            return result(msg,rows,"term"+n)
        if re.search(r"по выбору|на выбор",q):
            return result("В плане четыре пары по выбору. В каждой паре выбирают одну дисциплину.",[k for k in nav.c if nav.c[k]['choice']],"list")
        if "котеленко" in q:
            return result("С. А. Котеленко руководит курсовой по машинному обучению и указан среди составителей двух программ.",[k for typ,k in nav.graph.successors(("person","С. А. Котеленко")) if typ=="course"],"people")
        if "сколько" in q and re.search(r"набрал|моих|получил|закрыл|у меня",q):
            msg=f"По вашим отметкам — {nav.credits()} из 120 з. е. Факультативы не входят в сумму."
            if re.search(r"\bзачет(?:ы|ов|а)?\b",q):
                msg="Зачёт — форма контроля. Прогресс по плану считается в зачётных единицах. "+msg
            return result(msg,[key for key in nav.c if key in nav.done],"list")
        if re.search("доступн|что (?:еще )?можно (?:начать|изучать|взять)|что дальше",q):
            ready=[k for k in nav.c if nav.status(k) in {"Нет указанных требований","Подготовка учтена"}]
            return result("По вашим отметкам предварительная подготовка не требуется или уже пройдена." if ready else "Новых дисциплин без недостающих требований нет.",ready,"list")
        if "курсов" in q and "работ" in q:
            return result("Курсовая работа предусмотрена по дисциплине «Технологии анализа данных и машинное обучение» в третьем семестре.",["20"])
        suggestions=suggest_titles(nav,q)
        if suggestions:
            return result("Похоже, в названии опечатка. Выберите подходящий курс, чтобы открыть подготовку.",suggestions,"list")
        if hits and hits[0]["score"]>=.21 and re.search(r"предмет|дисциплин|изуча|практик|подготов|управлен|проект|курс|метод",q):
            return result("Уточните дисциплину. По тексту подходят эти записи.",[h["id"] for h in hits],"list")
        return result("Не нашёл ответа в плане МБИ-25-1.",[],"no_match")
    # Условный вопрос о пропуске не меняет отметки студента.
    missed=bool(re.search(r"не (?:прош[её]л|изучил|закрыл|сдал|знаю|закончил)\w*",q))
    if len(keys)==1 and missed and not selected:
        k=keys[0]; linked=nav.links(k)
        if linked:
            return result("«"+nav.short(k)+"» указан в подготовке к этим дисциплинам. Отметки в зачётке не менялись.",linked,"list")
        return result("В разобранных программах других предметов «"+nav.short(k)+"» не указан как предварительный. Это не решение о допуске.",[k])
    if len(keys)>1:
        if len(keys)==2 and (missed or re.search(r"нуж|требу|обязател|перед|\bпосле\b|\bбез\b|\bесли\b|зависит от|предшеству|\bзатем\b|\bчтобы\b",q)) and set(keys)!={"1","2"}:
            direction=relation_direction(nav,q,keys)
            if direction:
                a,b=direction
                if nx.has_path(nav.dag,a,b):
                    path=nx.shortest_path(nav.dag,a,b)
                    return result(("По пункту 2.1 подготовка прямая: " if len(path)==2 else "Подготовка связана через промежуточную дисциплину: ")+" → ".join(map(nav.short,path))+". Это рекомендация для подготовки, не решение о допуске.",path[1:])
                return result("В разобранных разделах 2.1 такой зависимости не найдено. Официальный допуск в каталоге не устанавливается.",[b])
        return result("Уточните, какая дисциплина вас интересует.",keys,"list")
    k=keys[0]
    c=nav.c[k]
    if not selected:
        if re.search("как записаться|как попасть|допуск|зачисл|можно ли",q):
            return result("Условия официального допуска в каталоге не указаны. Ниже — подготовка по рабочей программе.",keys,"route")
        explicit_topic=re.search(r"чему учат|что изуча|о чем|темы",q)
        if not explicit_topic and (re.search(r"объем|нагрузк|трудоемкост|час|экзам|семестр|\bкогда\b|зачет|кредит|з\. ?е|контрол|сколько|курсовая",workload_q) or re.search(r"како\w*\s+курс",workload_q)):
            if k in {"1", "2"}:
                in_scope = ([term] if term else [n for n in c["terms"] if (int(n)+1)//2 == int(year)]
                            if year else list(c["terms"]))
                if in_scope and all(n in c["terms"] for n in in_scope):
                    return result(course_card(nav, k, terms=in_scope, preparation=False), keys)
            if term and term not in c["terms"]:
                return result(f"В {term}-м семестре этой дисциплины нет. По учебному плану: {workload(c)}.",keys)
            if year and not term:
                terms = [n for n in c["terms"] if (int(n)+1)//2 == int(year)]
                if not terms:
                    return result(f"На {year}-м курсе этой дисциплины нет. По учебному плану: {workload(c)}.",keys)
                return result("; ".join(workload(c,n) for n in terms),keys)
            if re.search(r"како\w*\s+курс",workload_q) and not re.search(r"час|зачетн|кредит",workload_q):
                years = sorted({str((int(n)+1)//2) for n in c["terms"]})
                if years:
                    return result("Курс обучения: "+", ".join(years)+". "+workload(c)+".",keys)
            return result(workload(c,term),keys)
        if re.search("кто|ведет|преподават|автор|лектор",q):
            if k=="20":return result("Курсовую ведёт С. А. Котеленко. В программе указаны два составителя.",keys)
            return result("Преподаватель группы не подтверждён. Составители программы указаны в источнике." if c["authors"] else "В загруженных документах преподаватель не указан.",keys)
        if re.search("после|открыва|зачем|для каких",q):
            linked=nav.links(k)
            return result("Эту дисциплину указывают в разделе 2.1 следующих программ." if linked else "Дальнейшие связи по разделам 2.1 не найдены.",linked or keys,"list")
        if explicit_topic or re.search(r"\b(?:rag|llm|sql|postgres\w*|dbeaver)\b",q):
            return result(c["title"]+". "+(c["note"] if k=="20" else c["topic"]+"."),keys)
    bare = bool(title_keys) or bool(selected)
    if bare and c["url"] and not c["requirements"] and not c["external"]:
        return result(course_card(nav, k), keys, "card")
    plan=nav.route(k)
    if k in nav.done:text="Эта дисциплина уже отмечена как пройденная."
    elif not c["url"]:text="Сведения о нагрузке есть в плане. Требования к подготовке нужно уточнить на кафедре."
    elif plan["missing"]:
        count=len(plan['missing']); plural="дисциплина" if count==1 else "дисциплины" if 2<=count<=4 else "дисциплин"
        text=f"{nav.short(k)}: в маршруте подготовки ещё {count} {plural}."
    elif c["external"]:text="Часть требований не удалось сопоставить с этим планом."
    elif c["requirements"]:text="Все дисциплины из списка подготовки уже отмечены."
    else:text=f"«{nav.short(k)}»: в рабочей программе нет требований к предварительной подготовке."
    return result(text,keys,"route")

