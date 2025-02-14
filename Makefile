install:
	conda create -n lpp -c conda-forge datalad
	datalad install https://github.com/OpenNeuroDatasets/ds003643.git
	datalad get -d ds003643 ds003643/stimuli
	datalad get -d ds003643 ds003643/annotation
	pip install torch torchaudio nilearn ipykernel matplotlib himalaya natsort surfplot transformers ipywidgets ipympl tiktoken protobuf sentencepiece nltk voxelwise_tutorials accelerate simalign
	# NOTE install surfplot latest version from GitHub
	conda install mesalib --channel conda-forge --override-channels --freeze-installed
	# search for vtk using `conda search vtk` and then find the build with omesa
	conda install vtk==9.3.1=osmesa_py312hf4758c4_114 --channel conda-forge --override-channels --freeze-installed

clean:
	# takes 2:30 hrs
	python code/clean.py

atlas:
	# takes 0:30 hrs
	python code/atlas.py

groups:
	python code/compute_groups.py

isc:
	python code/isc-temporal.py

bert_embs:
	python code/mbart.py -m "google-bert/bert-base-uncased" -l EN
	python code/mbart.py -m "google-bert/bert-base-chinese" -l CN
	python code/mbart.py -m "dbmdz/bert-base-french-europeana-cased" -l FR
	python code/mbart.py -m "google-bert/bert-base-multilingual-uncased"

align_langs:
	python code/align_langs.py -f EN -t FR

enc_audio:
	python code/encoding.py -m "spectral"
	python code/encoding.py -m "whisper-large-v3"

enc_bert:
	python code/encoding.py -m "bert-base-uncased" -l EN
	python code/encoding.py -m "bert-base-chinese" -l CN
	python code/encoding.py -m "bert-base-french-europeana-cased" -l FR
	python code/encoding.py -m "bert-base-multilingual-uncased"

enc_across:
	python code/encoding.py -m "bert-base-french-europeana-cased" -r FR -l EN --suffix _fr
	python code/encoding.py -m "bert-base-uncased" -r EN -l FR --suffix _en

enc_across2:
	python code/encoding.py -m "bert-base-multilingual-uncased" -r FR -l EN --suffix _fr
	python code/encoding.py -m "bert-base-multilingual-uncased" -r EN -l FR --suffix _en
