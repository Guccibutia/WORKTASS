"""Read the MISIS plan and use section 2.1 of each syllabus for directed edges."""
import json
from pathlib import Path
import networkx as nx

def load():
    return json.loads(Path(__file__).with_name("data").joinpath("catalog.json").read_text(encoding="utf-8"))

def workload(course,term=None):
    rows = course["terms"].items()
    return " · ".join(f"{n} семестр — {z} з. е., {36*z} ч., {control}" for n,(z,control) in rows if not term or n==term)

class Navigator:
    def __init__(self,data,done=()):
        self.data=data
        self.c={c["id"]:c for c in data["courses"]}
        self.done=set(done)&self.c.keys()
        self.blocks={}
        self.graph=nx.DiGraph()
        self.graph.add_node(("student","me"))
        self.dag=nx.DiGraph()
        self.dag.add_nodes_from(self.c)
        for k,c in self.c.items():
            node=("course",k)
            self.graph.add_node(node)
            if c["choice"]:
                self.blocks.setdefault(c["choice"],[]).append(k)
            for before in c["requirements"]:
                if before not in self.c:
                    raise ValueError(before)
                self.dag.add_edge(before,k)
                self.graph.add_edge(("course",before),node,relation="preparation")
            for author in c["authors"]:
                self.graph.add_edge(("person",author),node,relation="syllabus_author")
            if k in self.done:
                self.graph.add_edge(("student","me"),node,relation="completed")
        if not nx.is_directed_acyclic_graph(self.dag):
            raise ValueError("Цикл в программах дисциплин")
        self.graph.add_edge(("person","С. А. Котеленко"),("course","20"),relation="coursework_supervisor")

    def short(self,k):
        return self.c[k]["short"]

    def group(self,k):
        return self.blocks.get(self.c[k]["choice"],[k])

    def label(self,k):
        return " или ".join(self.short(v) for v in self.group(k))

    def status(self,k):
        if k in self.done:
            return "Пройдено"
        if self.done.intersection(self.group(k)):
            return "Выбрана альтернатива"
        if not self.c[k]["url"] or self.c[k]["external"]:
            return "Уточнить на кафедре"
        if self.route(k)["missing"]:
            return "Нужна подготовка"
        return "Подготовка учтена" if self.c[k]["requirements"] else "Нет указанных требований"

    def route(self,k):
        # Both alternatives in each referenced plan block have identical predecessors.
        # Keep raw edges for citations and combine alternatives only for planning.
        required=nx.ancestors(self.dag,k)
        direct=self.c[k]["requirements"]
        def unique(keys):
            return list(dict.fromkeys(self.group(x)[0] for x in keys))
        pending=[v for v in self.c if v in required and not self.done.intersection(self.group(v))]
        layers=[unique(sorted(row,key=int)) for row in nx.topological_generations(self.dag.subgraph(pending))]
        missing=[x for layer in layers for x in layer]
        indirect=[x for x in missing if x not in unique(direct)]
        return dict(missing=missing,direct=[x for x in missing if x not in indirect],
                    indirect=indirect,layers=layers,required=required)

    def semester(self,n):
        return [k for k,c in self.c.items() if n in c["terms"]]

    def credits(self):
        counted=set()
        total=0
        for k in self.done:
            course=self.c[k]
            if course["optional"] or course["choice"] in counted:
                continue
            if course["choice"]:
                counted.add(course["choice"])
            total+=sum(v[0] for v in course["terms"].values())
        return total

    def links(self,k):
        return [v for typ,v in self.graph.successors(("course",k)) if typ=="course"]

    def facts(self,k):
        c=self.c[k]
        facts=[f'{c["title"]}. {workload(c)}.']
        if c["requirements"]:
            facts.append("В разделе 2.1 перечислены дисциплины: "+", ".join(self.c[v]["title"] for v in c["requirements"])+".")
        if c["note"]:
            facts.append(c["note"])
        return facts

