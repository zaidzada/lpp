install:
	conda create -n lpp -c conda-forge datalad
	datalad install https://github.com/OpenNeuroDatasets/ds003643.git
	datalad get -d ds003643 ds003643/stimuli
	datalad get -d ds003643 ds003643/annotation
	pip install torch torchaudio nilearn ipykernel matplotlib himalaya natsort surfplot transformers ipywidgets ipympl tiktoken protobuf sentencepiece nltk voxelwise_tutorials accelerate
	conda install mesalib --channel conda-forge --override-channels --freeze-installed
	# search for vtk using `conda search vtk` and then find the build with omesa
	conda install vtk==9.3.1=osmesa_py312hf4758c4_114 --channel conda-forge --override-channels --freeze-installed

clean:
	# takes 2:30 hrs
	python code/clean.py

atlas:
	# takes 0:30 hrs
	python code/atlas.py

bert:
	python code/mbart.py -m "google-bert/bert-base-uncased" -l EN
	python code/mbart.py -m "google-bert/bert-base-chinese" -l CN
	python code/mbart.py -m "dbmdz/bert-base-french-europeana-cased" -l FR
	python code/mbart.py -m "google-bert/bert-base-multilingual-uncased"

enc_bert:
	python code/encoding.py -m "bert-base-uncased" -l EN CN FR --first-lang
	python code/encoding.py -m "bert-base-chinese" -l CN EN FR --first-lang
	python code/encoding.py -m "bert-base-french-europeana-cased" -l FR EN CN --first-lang
	python code/encoding.py -m "bert-base-multilingual-uncased"

enc:
	python code/encoding.py -m "bert-base-multilingual-uncased" --first-lang -l EN CN FR --suffix _en
	python code/encoding.py -m "bert-base-multilingual-uncased" --first-lang -l CN FR EN --suffix _cn
	python code/encoding.py -m "bert-base-multilingual-uncased" --first-lang -l FR EN CN --suffix _fr


groups:
	python code/compute_groups.py

isc:
	python code/isc-temporal.py

encoding:
	python code/encoding.py