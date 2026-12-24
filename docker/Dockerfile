# ARG GIT_BRANCH="container"

FROM anaconda/miniconda:26.9.4

ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=true

COPY ./environment.yaml /root/environment.yaml
WORKDIR /root/
RUN conda create -f environment.yaml
RUN conda clean --all --yes
RUN conda config --set default_activation_env cof
ENV PATH="/opt/miniconda3/envs/cof/bin:${PATH}"

RUN apt update && apt install -y montage

# Install the package
ADD https://github.com/Lachimax/craft-optical-followup.git#container /root/craft-optical-followup/
WORKDIR /root/craft-optical-followup/
RUN conda run --no-capture-output -n cof python -m pip install .
WORKDIR /root/
COPY ./docker/config.yaml /root/.craftutils/config.yaml
RUN mkdir /root/data
RUN mkdir /root/param
RUN mkdir /root/esoreflex
RUN mkdir /root/esodata
RUN mkdir /root/esodata/input
RUN mkdir /root/esodata/output

# CMD ["ls", "-a", "/craft-optical-followup/*"]
WORKDIR /root/
CMD ["sleep", "infinity"]
