run:
	docker run --gpus all -it \
		-v "${PWD}":/home/app/ \
		-e DISPLAY=$DISPLAY \
		sdxl_docker:v3