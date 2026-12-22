from copy import copy
from html import escape
from pathlib import Path
import re
from time import monotonic
from urllib.parse import urlencode
import networkx as nx
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from navigator import load, Navigator, workload
from search import ChromaSearch
from query import answer
from llm import ollama_answer
from local_citation import AUTO_CITATION_DEADLINE, LocalCitations
from evidence import route_evidence
from config import LOCAL_MODEL_ENABLED, MODEL

st.set_page_config(
    page_title="Академический навигатор — Тасс Герман Артемович, группа МБИ-25-1-1 (НИТУ МИСИС)",
    page_icon=str(Path(__file__).with_name("favicon.svg")),
    layout="wide",
)
st.html(Path(__file__).with_name("style.css"))
TERM_CREDITS={"1":29,"2":31,"3":30,"4":30}
state=st.session_state

@st.cache_resource(show_spinner="Открываем учебный план…")
def resources():
    d=load()
    base = Navigator(d)
    nx.freeze(base.dag)
    nx.freeze(base.graph)
    return d, ChromaSearch(d), base


@st.cache_resource
def local_citations():
    return LocalCitations()

data,index,base_nav=resources()
ids=[row["id"] for row in data["courses"]]
def flag(k):
    # Новые ключи флажков после сброса предотвращают восстановление старых отметок.
    epoch=state.get("record_epoch",0)
    return f"credit_{k}_{epoch}" if epoch else "credit_"+k

if "record_done" not in state:
    saved=set(st.query_params.get("done", "").split(","))
    state.record_done=[k for k in ids if k in saved]
    state.record_epoch=0
nav=copy(base_nav)
nav.done=set(state.record_done) & base_nav.c.keys()
# Общий граф неизменяем; отметки сохраняются только в сеансе.
nav.graph=base_nav.graph.copy()
nav.graph.add_edges_from([(("student","me"),("course",k)) for k in nav.done],relation="completed")
c=nav.c
if "loaded_location" not in state:
    course=st.query_params.get("course")
    if course in c:
        state.course_choice=course
        state.selected_course=course
        state.question=c[course]["title"]
    state.loaded_location=True

def hint(text):
    st.html(f'<div class="hint">{escape(text)}</div>')

def clear():
    state.pop("note",None)
    state.pop("failure",None)

def mark(key=None):
    if key is None:
        state.record_done=[]
        state.record_epoch+=1
    else:
        done=set(state.record_done)
        if state.get(flag(key),False):
            done.add(key)
        else:
            done.discard(key)
        state.record_done=[k for k in ids if k in done]
    if state.record_done:
        st.query_params["done"]=",".join(state.record_done)
    elif "done" in st.query_params:
        del st.query_params["done"]
    clear()

def cancel_citation():
    request=state.pop("auto_citation",None)
    if request and request["future"] is not None:
        request["future"].cancel()


def choose(k=None):
    key=k if k is not None else state.get("course_choice")
    if key not in c:
        return
    cancel_citation()
    state.pop("demo_route",None)
    state.pop("need_course",None)
    state.course_choice=key
    state.selected_course=key
    state.question=c[key]["title"]
    st.query_params["course"]=key
    clear()

def check_course():
    key=state.get("course_choice")
    if key in c:
        choose(key)
    else:
        state.need_course=True


def demo():
    choose("20")
    state.demo_route=True


def example_questions():
    questions = [
        "Сколько часов в программе?",
        "Сколько часов на первом курсе?",
        "Сколько часов на втором курсе?",
        "Сколько зачётных единиц в программе?",
        "Что нужно пройти перед машинным обучением?",
        "Нужны ли базы данных перед машинным обучением?",
        "Сколько часов по машинному обучению?",
        "Сколько часов по базам данных?",
        "Сколько часов по информационной безопасности?",
        "Какие дисциплины по выбору?",
        "Какие есть практики?",
        "Сколько зачётных единиц у меня?",
        "Что сдавать в третьем семестре?",
    ]
    for ordinal in ("в первом", "во втором", "в третьем", "в четвёртом"):
        questions.extend([
            f"Сколько часов {ordinal} семестре?",
            f"Сколько зачётных единиц {ordinal} семестре?",
            f"Какие дисциплины {ordinal} семестре?",
            f"Какие экзамены {ordinal} семестре?",
            f"Какие зачёты {ordinal} семестре?",
        ])
    questions.extend(row["title"] for row in data["courses"])
    questions.extend(f"Сколько часов: {row['title']}?" for row in data["courses"])
    return list(dict.fromkeys(questions))


def question_label(question):
    # Один вопрос поддерживает несколько обозначений периода.
    periods = (("первом", "1", "I"), ("втором", "2", "II"),
               ("третьем", "3", "III"), ("четвёртом", "4", "IV"))
    for word, number, roman in periods:
        match = re.search(rf"\b{word}\s+(курс|семестр)е\b", question.lower())
        if match:
            return f"{question} · {number}-й / {roman} {match[1]}"
    return question


@st.cache_resource
def suggestion_index(questions):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    matrix = vectorizer.fit_transform([q.lower().replace("ё", "е") for q in questions])
    return vectorizer, matrix


def nearest_questions(question):
    candidates = tuple(example_questions())
    vectorizer, matrix = suggestion_index(tuple(map(question_label,candidates)))
    vector = vectorizer.transform([question.replace("ё", "е")])
    scores = (matrix @ vector.T).toarray().ravel()
    scored = sorted(zip(scores, candidates), key=lambda x: -x[0])
    # Варианты без сходства не предлагаются.
    return [label for score, label in scored if score > 0.0][:3]


def ask_suggestion(question):
    state.draft = question
    ask()


def ask():
    question=(state.get("draft") or "").strip()[:500]
    if question!=state.get("question"):
        cancel_citation()
    state.pop("demo_route",None)
    state.pop("need_course",None)
    state.selected_course=None
    state.question=question
    if "course" in st.query_params:
        del st.query_params["course"]
    clear()

def record():
    with st.container(key="progress"):
        credits=nav.credits()
        st.html(f'''<h2 class="record-title" id="record-panel">Моя зачётка</h2>
          <div class="count">{credits} <span>из 120 з. е.</span></div>
          <div class="meter" role="progressbar" aria-label="Зачётные единицы"
              aria-valuenow="{credits}" aria-valuemin="0" aria-valuemax="120"
              aria-valuetext="{credits} из 120 зачётных единиц">
            <div style="width:{min(100, credits/120*100):.3f}%"></div>
          </div>''')
        with st.popover("Отметить дисциплины",width="stretch"):
            hint("Отмечайте дисциплину после прохождения всех её семестров. В паре по выбору достаточно одного.")
            with st.container(height=330,border=False):
                for n in "1234":
                    st.markdown(f"**{n} семестр**")
                    for k in nav.semester(n):
                        row=c[k]
                        if next(iter(row["terms"]))!=n:continue
                        label=nav.short(k)
                        if len(row["terms"])>1:label+=" · "+"–".join(row["terms"])+" сем."
                        if row["choice"]:label+=" · ДВ "+row["choice"]
                        widget_key=flag(k)
                        if widget_key not in state:
                            state[widget_key]=k in nav.done
                        st.checkbox(label,key=widget_key,on_change=mark,args=(k,),help=row["title"])
            st.button("Снять все отметки",on_click=mark,disabled=not nav.done)
        if nav.done:
            with st.expander(f"Пройдено · {len(nav.done)}"):
                for k in ids:
                    if k in nav.done:st.write(nav.short(k))
            hint("Сохраните страницу в закладках: отметки сохраняются в адресе.")
        else:hint("Отметки убирают уже пройденные предметы из маршрута.")
        if any(len(nav.done.intersection(g))>1 for g in nav.blocks.values()):
            hint("В одной паре выбраны оба предмета. Нагрузка блока учтена один раз.")
        if any(nav.route(k)["missing"] for k in nav.done):
            hint("У части пройденных предметов есть неотмеченные требования. Проверьте зачётку.")

def link(url,page,caption):
    st.link_button(caption,url+"#page="+str(page))

def source(k):
    row=c[k]
    with st.expander("Источник · "+nav.short(k)):
        st.markdown("**"+row["title"]+"**")
        st.write(workload(row))
        if row["url"]:
            if row["authors"]:st.write("Составители программы — "+", ".join(row["authors"]))
            st.markdown("**Пункт 2.1. Предварительная подготовка**")
            for x in row["requirements"]:st.write("• "+c[x]["title"])
            for subject in row["external"]:st.write("• "+subject+" (нет в этом плане)")
            if not row["requirements"] and not row["external"]:st.write("Предварительные дисциплины не перечислены.")
            link(row["url"],3,"Рабочая программа · с. 3 ↗")
            if k=="20":link(row["url"],5,"Лекция 8 о RAG · с. 5 ↗")
        for page in sorted({3 if int(n)<3 else 4 for n in row['terms']}):
            link(data["plan"],page,f"Открыть учебный план · с. {page} ↗")

def route(k):
    row=c[k]
    path=nav.route(k)
    if row["choice"]:
        alt=next(x for x in nav.group(k) if x!=k)
        hint("Дисциплина по выбору. Альтернатива — "+nav.short(alt)+(" (уже отмечена)." if alt in nav.done else "."))
    if k not in nav.done and path["missing"]:
        st.markdown("**Что нужно знать перед курсом**")
        for heading,key in [("Указано в программе курса","direct"),("Нужно для одного из этих предметов","indirect")]:
            if path[key]:st.write(heading+" — "+"; ".join(map(nav.label,path[key]))+".")
        st.markdown("**В каком порядке пройти**")
        for i,layer in enumerate(path["layers"]+[[k]],1):
            st.write(f"{i}. "+ "; ".join(nav.label(x) if x!=k else nav.short(k) for x in layer))
        hint("На одном шаге предметы можно готовить параллельно. Это порядок подготовки, а не решение о допуске.")
        if any(c[x]["choice"] for x in path["missing"]):hint("В каждой паре студент выбирает один предмет.")
    if row["external"]:
        st.warning("В программе также указаны предметы вне плана МБИ-25-1. Уточните их на кафедре. "+ "; ".join(row["external"]))
    unresolved=[nav.short(x) for x in ids if x in path["required"] and (not c[x]["url"] or c[x]["external"])]
    if unresolved:hint("Для этих предметов подтверждены не все связи: "+", ".join(unresolved)+".")
    if nav.links(k):
        with st.expander("Где пригодится этот предмет"):
            for x in nav.links(k):st.write(c[x]["title"])

def explain(q,result):
    k=result["keys"][0]
    options=route_evidence(nav,k)
    if not options:
        return
    if st.button("Повторить сверку" if state.get("failure") else "Подобрать фрагмент РПД",key="explain"):
        clear()
        try:
            with st.spinner("Подбираем фрагмент рабочей программы…"):
                state.note=ollama_answer(MODEL,q,options)
        except TimeoutError:
            state.failure="Время ожидания истекло."
        except OSError:
            state.failure="Сверка сейчас недоступна."
        except (ValueError,TypeError):
            state.failure="Не удалось подобрать фрагмент."
        st.rerun()
    if state.get("failure"):st.warning(state.failure+" Маршрут и источники доступны. Проверьте, что Ollama запущена и модель скачана.")
    if state.get("note"):
        hint("Пояснение по рабочей программе:")
        st.write(re.sub(r"\s*\[\d+\]", "", state.note))
        cited = re.findall(r"\[(\d+)\]",state.note)
        for ref in dict.fromkeys(cited):
            if ref in c and c[ref]["url"]:
                link(c[ref]["url"],3,"К программе: "+nav.short(ref)+" ↗")

def show_local_citation(question, key):
    request=state.get("auto_citation")
    signature=(question, key)
    if request is None or request["signature"]!=signature:
        cancel_citation()
        records=route_evidence(base_nav,key)
        request={"signature":signature,"future":local_citations().submit(MODEL,question,records),
                 "deadline":monotonic()+AUTO_CITATION_DEADLINE,"value":None}
        state.auto_citation=request
    waiting=request["future"] is not None

    @st.fragment(run_every=.6 if waiting else None)
    def citation_fragment():
        current=state.get("auto_citation")
        if current is None or current["signature"]!=signature:
            return
        job=current["future"]
        if job is not None and (job.done() or monotonic()>=current["deadline"]):
            if job.done() and not job.cancelled() and monotonic()<current["deadline"]:
                current["value"]=job.result()
            else:
                job.cancel()
            current["future"]=None
            st.rerun()
        if not current["value"] and current["future"] is None:
            hint("Локальная сверка недоступна. Поиск, маршрут и источники работают без модели.")
        if current["value"]:
            refs=re.findall(r"\[(\d+)\]",current["value"])
            text=re.sub(r"\s*\[\d+\]","",current["value"])
            if len(text)>172:
                text=text[:171].rsplit(" ",1)[0].rstrip(";,.:")+"…"
            with st.container(key="auto_citation_note"):
                hint("По рабочей программе · локальная Qwen")
                st.write(text)
                for ref in dict.fromkeys(refs):
                    if ref in c and c[ref]["url"]:
                        link(c[ref]["url"],3,"Открыть источник ↗")
    citation_fragment()


def course_action(key, widget_key):
    st.button("Открыть курс: "+nav.short(key),key=widget_key,on_click=choose,args=(key,))


def render():
    q=state.question
    if state.get("last")!=q:
        state.hits=index.search(q)
        state.last=q
    r=answer(nav,q,state.hits,state.get("selected_course"))
    keys=r["keys"]
    with st.container(key="result"):
        from_question=not state.get("selected_course")
        sample=state.get("demo_route",False) and r["mode"]=="route" and keys==["20"]
        if from_question:
            st.html('<div class="eyebrow" id="route-result">Ответ по учебному плану</div>')
            st.caption(q or "Пустой вопрос")
            st.write(r["text"])
            if len(keys)==1 and r["mode"] in {"route","info","people"}:
                k=keys[0]
                steps=nav.route(k)["layers"] if r["mode"]=="route" and k not in nav.done else []
                if steps and steps[0]:
                    names="; ".join(nav.label(item) for item in steps[0][:2])
                    hint("Начните с: "+names+". Полный список в курсе.")
                course_action(k,"question_course_"+k)
                if LOCAL_MODEL_ENABLED and r["mode"]=="route" and c[k]["url"]:
                    show_local_citation(q,k)
                if c[k]["url"]:
                    link(c[k]["url"],3,"Рабочая программа курса ↗")
                if r["mode"] == "info" and re.search(r"час|экзам|семестр|зач[её]т|кредит|контрол", q.lower()):
                    for page in sorted({3 if int(n) < 3 else 4 for n in c[k]["terms"]}):
                        link(data["plan"], page, f"Учебный план · {page - 2} курс ↗")
                return
        else:
            st.html(f'<h3 id="route-result" class="route-heading">{escape(r["text"])}</h3>')
        if sample and "7" not in nav.done and "7" in nav.route("20")["missing"]:
            st.html('<p class="sample-next">Чтобы проверить пересчёт маршрута, отметьте освоенные дисциплины '
                    'в блоке <a href="#record-panel" target="_self">«Моя зачётка»</a>. Для примера выберите «Базы и хранилища данных».</p>')
        elif sample and "7" in nav.done:
            st.html('<p class="sample-next">«Базы и хранилища данных» отмечены. В списке остались только непройденные предметы.</p>')
        if r["mode"]=="clarify_python":
            hint("Например: «Нужен ли Python для машинного обучения?»")
            st.button("Посмотреть подготовку к машинному обучению",key="python_ml",on_click=choose,args=("20",))
        elif r["mode"]=="no_match":
            related = nearest_questions(q)
            if related:
                hint("Возможно, вы имели в виду:")
                for i, question in enumerate(related):
                    st.button(question, key=f"near_question_{i}", type="tertiary",
                              on_click=ask_suggestion, args=(question,))
            else:
                hint("Начните с названия дисциплины или уточните курс или семестр.")
        elif r["mode"].startswith("total"):
            pages = (3,) if r["mode"] == "total1" else (4,) if r["mode"] == "total2" else (3, 4)
            for page in pages:
                link(data["plan"],page,f"Учебный план · {page - 2} курс ↗")
        elif r["mode"].startswith("term") or r["mode"]=="list":
            for k in keys:
                term=r["mode"][-1] if r["mode"].startswith("term") else None
                label=nav.short(k)+(" · выбор "+c[k]["choice"] if c[k]["choice"] else "")
                if from_question and not term:
                    course_action(k,"answer_"+k)
                else:
                    st.button(label,key="answer_"+k,type="tertiary",on_click=choose,args=(k,))
                    hint(workload(c[k],term))
            if keys or r["mode"].startswith("term"):
                link(data["plan"],4 if r["mode"] in ("term3","term4") else 3,"Источник · учебный план ↗")
        elif keys:
            k=keys[0]
            if r["mode"]=="route":
                hint(workload(c[k]))
                route(k)
                if c[k]["note"]:hint(c[k]["note"])
            for x in keys:source(x)
            if r["mode"]=="route":
                for x in c[k]["requirements"]:
                    if c[x]["requirements"]:source(x)
            if LOCAL_MODEL_ENABLED and len(keys)==1 and r["mode"]=="route":explain(q,r)
        if state.hits and keys and r["mode"] not in ("term1","term2","term3","term4"):
            with st.expander("Как искали"):
                hint("Три ближайших фрагмента по тексту. Требования проверяются отдельно по связям программ.")
                for h in state.hits:st.write(h["text"])

def course_href(key, term):
    params={"semester":term,"course":key}
    if state.record_done:
        params["done"]=",".join(state.record_done)
    return escape("?"+urlencode(params)+"#route-result",quote=True)


def discipline_plural(n):
    if n%10 == 1 and n%100 != 11:
        return "дисциплина"
    if 2 <= n%10 <= 4 and not 12 <= n%100 <= 14:
        return "дисциплины"
    return "дисциплин"


def course_status(key):
    native=nav.status(key)
    if native=="Уточнить на кафедре":
        return ("Нет данных в РПД" if not c[key]["url"] else "Не все связи подтверждены"), False
    if native=="Нужна подготовка":
        n=len(nav.route(key)["missing"])
        return f"Требуется повторить: {n} {discipline_plural(n)}", True
    return native, False


def course_row(key, term, elective=False):
    row=c[key]
    z,control=row["terms"][term]
    title=escape(row["title"])
    url=course_href(key,term)
    label,actionable=course_status(key)
    status=(f'<a class="status-link" href="{url}" target="_self" aria-label="{escape(label+": "+row["title"],quote=True)}">{escape(label)}</a>'
            if actionable else '<span class="table-status">'+escape(label)+'</span>')
    optional=' <small class="table-optional">(факультатив)</small>' if row["optional"] else ''
    row_type=' class="elective-row"' if elective else ''
    return (f'<tr{row_type} role="row"><th scope="row" role="rowheader"><a class="course-link" href="{url}" target="_self">{title}</a>{optional}</th>'
            f'<td role="cell" class="load-cell">{z} з. е. / {36*z} ч.</td><td class="control-cell" role="cell">{escape(control[:1].upper()+control[1:])}</td><td role="cell" class="status-cell">{status}</td></tr>')


def select_semester():
    term=state.get("active_term")
    if term in TERM_CREDITS:
        st.query_params["semester"]=term


def semester_catalogue():
    with st.container(key="catalogue"):
        st.html('<h2 class="catalogue-title">Дисциплины по семестрам</h2>')
        default=st.query_params.get("semester","3")
        if default not in TERM_CREDITS:
            default="3"
        term=st.segmented_control("Семестр",list(TERM_CREDITS),default=default,
                                 format_func=lambda n:n+" семестр",selection_mode="single",key="active_term",
                                 label_visibility="collapsed",required=True,on_change=select_semester)
        st.html(f'<p class="term-summary">{TERM_CREDITS[term]} з. е. без факультативов</p>')
        parts=['<div class="curriculum-wrap"><table class="curriculum" role="table">',
               f'<caption class="sr-only">Дисциплины: {term} семестр</caption>',
               '<colgroup><col class="col-name"><col class="col-load"><col class="col-control"><col class="col-status"></colgroup>',
               '<thead role="rowgroup"><tr role="row"><th scope="col" role="columnheader">Дисциплина</th><th scope="col" role="columnheader">Объём</th>'
               '<th scope="col" role="columnheader">Форма контроля</th><th scope="col" role="columnheader">Пререквизиты</th></tr></thead>']
        seen=set()
        for key in nav.semester(term):
            choice=c[key]["choice"]
            if not choice:
                parts+=['<tbody role="rowgroup">',course_row(key,term),'</tbody>']
            elif choice not in seen:
                seen.add(choice)
                parts.append('<tbody class="elective-group" role="rowgroup"><tr class="elective-heading" role="row">'
                             '<th scope="rowgroup" role="rowheader" colspan="4">Дисциплины по выбору (учитывается 1 из 2)</th></tr>')
                parts.extend(course_row(option,term,True) for option in nav.blocks[choice] if term in c[option]["terms"])
                parts.append('</tbody>')
        parts.append('</table></div>')
        st.html(''.join(parts))
    with st.expander("Откуда данные и как читать маршрут"):
        st.write("План МБИ-25-1 утверждён 28 мая 2026 года для набора 2025 года. Нагрузка и контроль взяты из плана, связи — из пункта 2.1 рабочих программ. Названия в зачётке сокращены.")
        st.write("Маршрут помогает подготовиться. Допуск и выбор дисциплин уточняйте на кафедре. Отметки личные, связи с Moodle нет.")
        link(data["plan"],1,"План МБИ-25-1 ↗")


st.html('<header class="system-nav"><div class="system-nav-inner">'
        '<span class="brand">НИТУ МИСИС — Академический навигатор</span>'
        '<span class="folio">Группа МБИ-25-1-1 · Магистратура</span></div></header>')
with st.container(key="working_area"):
    left,right=st.columns([70,30],gap="medium")
    with left:
        with st.container(key="intro"):
            st.html('<h1>Подготовка к курсу</h1>'
                    '<p class="intro-copy">Выберите предстоящую дисциплину. Навигатор покажет, что повторить и в каком порядке, с учётом уже пройденного.</p>'
                    + ('<p class="hint" style="margin:5px 0 0">Автономный режим: поиск и граф связей работают без локальной модели.</p>'
                       if not LOCAL_MODEL_ENABLED else '<p class="hint" style="margin:5px 0 0">Поиск и граф связей работают автономно. Подбор фрагмента РПД доступен при наличии локальной модели.</p>'))
        with st.container(key="search_panel"):
            field,action=st.columns([66,34],gap="small",vertical_alignment="center")
            with field:
                st.selectbox("Выберите предстоящую дисциплину",ids,index=None,format_func=lambda k:c[k]["title"]+(" · факультатив" if c[k]["optional"] else ""),
                             placeholder="Выберите предстоящую дисциплину",key="course_choice",label_visibility="collapsed")
            with action:
                st.button("Проверить подготовку к курсу",key="show_course",type="primary",on_click=check_course,width="stretch")
            if state.get("need_course"):
                st.html('<p class="course-prompt" role="status">Сначала выберите дисциплину из списка.</p>')
            st.button("Показать пример: машинное обучение",key="try_demo",type="tertiary",on_click=demo)
        has_result=state.get("question") is not None
        answered_question=has_result and not state.get("selected_course")
        if has_result and not answered_question:
            render()
        with st.container(key="extra_questions"):
            with st.expander("Задать вопрос по учебному плану",expanded=answered_question):
                hint("Начните печатать — появятся подходящие вопросы. Выберите вариант или введите свой вопрос, нажмите Enter, затем «Найти ответ».")
                with st.form("ask",border=False):
                    field,action=st.columns([82,18],gap="small",vertical_alignment="center")
                    with field:
                        st.selectbox("Вопрос по учебному плану",example_questions(),index=None,
                                     key="draft",placeholder="Например, сколько часов…",format_func=question_label,
                                     accept_new_options=True,filter_mode="fuzzy",label_visibility="collapsed")
                    with action:
                        st.form_submit_button("Найти ответ",type="secondary",on_click=ask,width="stretch")
                if answered_question:
                    render()
        with st.container(key="extra_curriculum"):
            with st.expander(
                "Учебный план по семестрам",
                expanded=st.query_params.get("semester") in TERM_CREDITS,
            ):
                semester_catalogue()
    with right:
        record()

st.html(
    '<div class="app-footer" role="contentinfo">'
    'Академический навигатор по дисциплинам и пререквизитам · '
    'Выполнил: Тасс Герман Артемович, группа МБИ-25-1-1 (НИТУ МИСИС), 2026'
    '</div>'
)
