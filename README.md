<div align="center">

# EasySceneGraphFusion

**A project for creating, fusing and manipulating scene graphs**

 [Paper]() | [Arxiv]() 

This package is an open-set/open-vocabulary scene graph fusion package for fusing multiple scene graphs together. The goal of this was to improve current scene graph generation processes through two distinct methods

</div>

- Fuse dissimilar scene graphs to capture more contextual information about a scene.
- Fuse similar scene graphs together to improve accuracy and reliability of the resultant scene graph. 

## Tested Packages:
### Scene Graph Generators (SGG)
- [**React++**](https://github.com/Maelic/SGG-Benchmark): Highly efficient and effective real time scene graph generation.
- [**IETrans**](https://github.com/waxnkw/IETrans-SGG.pytorch): Transer based model that can apply Internal or External `data transfer` to convert simple predicates into more informative ones.
- [**Reltr**](): Transformer based One-Stage SGG 
- [**RelateAnything**](): A open-set Two-Stage predicate prediction model that can be used alongside existing scene graph generators to create a single SGG process.

### Datasets:
- [**NuScenes**](https://www.nuscenes.org/): `Tested`: A driving centric dataset containing multiple camera perspectives and highly annotated images.
- [**Visual Genome**](https://homes.cs.washington.edu/~ranjay/visualgenome/index.html):`Tested` an ongoing effort to connect structured image concepts to language

## Installation

```bash
pip install .

python -m unittest discover -s EasySceneGraphFusion/tests/ -v   

```
> [!NOTE]
> To install the nuscene dependant code, please include the NuScenes dependencies: `pip install '.[nuscenes]'`. This package however currently requires `Numpy` <2.0.0 and python 3.9/3.13.

To compare open vocabulary scene graphs you will need to install one of the following methods, either `NLTK` or `FastText`

```bash
pip install .[nltk]

pip install .[fasttext]
```

## Usage

view the `cli` folder for scripts on how to use this package

### Top-k labels and predicates

`SceneObject.label` and `Relationship.predicate` store dictionaries of candidate
probabilities. String inputs (including older JSON files) remain accepted as
single-candidate distributions. Scores must be finite and nonnegative, with at
least one positive score; blank candidates are rejected. Supplied scores are
normalised to sum to one, discarding missing top-k probability mass.

```python
from EasySceneGraphFusion.core import SceneGraph, SceneObject, Relationship
from EasySceneGraphFusion.fusion import compare_triplet_f1

graph = SceneGraph("frame")
dog = graph.add_object(SceneObject({"dog": 0.8, "wolf": 0.2}))
car = graph.add_object(SceneObject("car"))
graph.add_relationship(Relationship(dog.uid, {"on": 0.7, "above": 0.3}, car.uid))

hard_f1 = compare_triplet_f1(graph, other_graph)
soft_f1 = compare_triplet_f1(graph, other_graph, soft=True)
```

Use `best_label` / `best_predicate` when a string is needed. Assign a complete
dictionary to update scores so it is validated and normalised; do not mutate
individual entries. `objects_by_label()` searches all retained candidates.
JSON exports now write dictionaries, so external consumers expecting strings
must be updated.

Standardisation sums probability mass when candidates map to the same canonical
name. Strict vocabulary and blacklist filtering remove candidates and
renormalise; empty objects are removed together with their incident edges.
Matching uses exact shared probability mass first, then Wu-Palmer similarity
on the remaining mass. Fusion averages distributions over each entire matched
group, weighted by detection confidence (equal weights if all are zero).
Detection confidence remains separate from candidate probabilities.

Relationship `"exact"` merging requires equal predicate distributions;
`"wupalmer"` compares distributions semantically; `"none"` retains separate
edges. Candidate predicates represent alternatives for one edge, not multiple
simultaneously true relationships.

`compare_scene_graphs()` keeps one-to-one object matching and compares predicate
overlap on matched endpoints, assigning parallel edges one-to-one. Its shared
relationship counts can therefore be fractional. Triplet F1 ignores boxes and
UUIDs and counts directed `(subject label, predicate, object label)` multisets,
including duplicates. Hard F1 uses the best candidates; soft F1 multiplies the
three probabilities, assuming independence, and compares shared triplet mass.
Both empty triplet collections score one; one empty collection scores zero.

### Fusion
Fuse a selection of scene graphs together, can deal with dissimilar vocabularies, by using the `natual language toolkit` and a knowledge graph, to link likely misclassifications. 
```bash
python3 scene_graph_project/cli/fuse.py \
  {any number of folders} \
  -o {output folder}
```

### Stabalisation
Track entities across consecutive scene graphs and save one compressed graph
```bash
python3 EasySceneGraphFusion/cli/stabalise.py \
 $GRAPHS path/to/graphs
 --images path/to/images \
 --o {output folder} 
```


### Stabalise Nuscenes 
> [!NOTE]
> this requires the nuscenes dataset loaded into a sqlite3 db. I've added the databasemanager class and some utility to make it easier to use.

```bash
python3 scene_graph_project/integrations/nuscenes/stabilise.py \
--save -o /mnt/sda1/Datasets/nuscenes/v1.0-mini/scene_graphs/stabalised_graphs_action2 \
 --samples-folder /mnt/sda1/Datasets/nuscenes/v1.0-mini/scene_graphs/samples/merged/ \
  --sweeps-folder /mnt/sda1/Datasets/nuscenes/v1.0-mini/scene_graphs/sweeps/merged/
```

### View Scene Graph

```bash
python3 scene_graph_project/cli/view.py {scene graph path}
```

## Package layout

- `EasySceneGraphFusion.core` contains the canonical models, format adapters,
  JSON I/O, and visualisation (`visualise_graph` and `overlay_graph`).
- `EasySceneGraphFusion.fusion` contains standardisation, matching, comparison,
  and graph fusion.
- `EasySceneGraphFusion.temporal` contains cross-frame tracking.
- `EasySceneGraphFusion.cli` contains command-line workflows.
- `EasySceneGraphFusion.integrations.nuscenes` contains NuScenes-specific
  utilities and orchestration.

The former `scene_graph_project.scene_graph_fusion` paths remain as
compatibility imports.



## TODO

#### - Conversion of Ego-centric, Allo-centric and Exo-centric scene graphs.
- [VLM-Grounder](https://github.com/InternRobotics/VLM-Grounder)
- [VIZOR](https://vivekmadhavaram.github.io/vizor/)
- [Vil3DRel](https://arxiv.org/pdf/2211.09646)


#### Improve stabalisation performance with 100s of entities and 1000s of predicates.
- take inspiration from relateanything, and do simple geometric matching, where the size of the objects and the distance between them are taken into account, and predicates are considered for hungarian matching when the chance that they could be the same relationship is similar. the goal is to break up one large comparison `N(N-1)` to a bunch of smaller `n(n-1)` comparisons.  
- Perhaps add more tightly integrated gpu support, so that instead of doing maths on the cpu, we pass it to the gpu and do it all in parallel.
#### incorporate a DL based method for aligning scene graph vocaularies
- give options for people, or in cases where the traditional symbolic approach doesn't work very well.
#### develop a way to specify a target predicate and object vocabulary which all input scene graphs are mapped to.
- goal is to instead of mapping scene graphs to each other, instead we map them all to a predefined vocabulary, entities and predicates that are too dissimilar are dropped. 
#### Make this work with graphs from other libraries such as `networkx` or `networkit`
- would allow for easier onboarding, and easily done with a simple class method to convert other graphs into one of these graphs, and then back again at the end. 

