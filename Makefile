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

misc:
	singularity build fmriprep-24.1.1.simg docker://nipreps/fmriprep:24.1.1
	singularity build mriqc-24.0.2.simg docker://nipreps/mriqc:23.0.2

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

bert_embs_across:
	python code/bert-across.py --input-language FR --model-language EN
	python code/bert-across.py --input-language EN --model-language FR

align_langs:
	python code/align_langs.py -f EN -t FR
	python code/align_langs.py -f FR -t EN

enc_audio:
	python code/encoding.py -m "spectral"
	python code/encoding.py -m "whisper-large-v3"

enc_bert:
	python code/encoding.py -m "bert-base-uncased" -l EN --layer=11
	python code/encoding.py -m "bert-base-chinese" -l CN --layer=11
	python code/encoding.py -m "bert-base-french-europeana-cased" -l FR --layer=11
	python code/encoding.py -m "bert-base-multilingual-uncased" --layer=11
	python code/encoding.py -m "bert-base-multilingual-uncased" --layer=0

enc_across:
	python code/encoding.py -m "bert-base-french-europeana-cased" -r FR -l EN --layer=0
	python code/encoding.py -m "bert-base-french-europeana-cased" -r FR -l EN --layer=11

	python code/encoding.py -m "bert-base-uncased" -r EN -l FR --layer=0
	python code/encoding.py -m "bert-base-uncased" -r EN -l FR --layer=11

enc_across_mbert:
	python code/encoding.py -m "bert-base-multilingual-uncased" -r FR -l EN --suffix _fr --layer=11
	python code/encoding.py -m "bert-base-multilingual-uncased" -r EN -l FR --suffix _en --layer=11
