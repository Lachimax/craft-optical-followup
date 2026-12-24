# ARG GIT_BRANCH="container"

FROM anaconda/miniconda:26.9.4

ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=true

COPY ./environment.yaml /root/environment.yaml
WORKDIR /root/
RUN conda create -f environment.yaml
RUN conda clean --all --yes
RUN conda config --set default_activation_env cof
# RUN conda init
# RUN conda activate cof

# Install the package
ADD https://github.com/Lachimax/craft-optical-followup.git#container /root/craft-optical-followup/
WORKDIR /root/craft-optical-followup/
RUN pip install .
WORKDIR /root/
COPY ./docker/config.yaml /root/.craftutils/config.yaml
RUN mkdir /root/data
RUN mkdir /root/param

# CMD ["ls", "-a", "/craft-optical-followup/*"]
WORKDIR /root/
CMD ["sleep", "infinity"]
