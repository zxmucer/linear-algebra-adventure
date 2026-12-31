"""165个明确考点的模板目录；题目规格和生成函数分离。"""
from dataclasses import dataclass
import random
from . import foundations, systems, spectra, geometry


@dataclass(frozen=True)
class Template:
    kp: str
    skill: str
    title: str
    category: str
    build: object
    index: int

    @property
    def id(self):
        return self.kp + '/' + self.skill


TEMPLATES = tuple(Template(kp, skill, title, category, module.BUILDERS[kp], index)
                  for module in (foundations, systems, spectra, geometry)
                  for kp, specs in module.SPECS.items()
                  for index, (skill, title, category) in enumerate(specs))
BY_ID = {spec.id: spec for spec in TEMPLATES}


def for_chapter(kp):
    return tuple(t for t in TEMPLATES if t.kp == kp)


def make(kp, template_id=None):
    choices = for_chapter(kp)
    if not choices:
        return None
    spec = BY_ID.get(template_id) if template_id else random.choice(choices)
    if spec is None or spec.kp != kp:
        return None
    q = spec.build(spec.index)
    q.update(kp_id=kp, skill=spec.skill, skill_title=spec.title,
             template_id=spec.id, category=spec.category,
             source='原创参数化练习；依据本项目课程知识整理')
    return q
