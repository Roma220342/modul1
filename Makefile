run:
	python run.py --config configs/config.yaml

install:
	pip install -r requirements.txt

clean:
	rm -rf artifacts/ logs/
