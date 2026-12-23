ARG GIT_BRANCH=development

FROM python:3.15.3
WORKDIR /

# Install the package
ADD https://github.com/Lachimax/craft-optical-followup.git#container /craft-optical-followup/
# ADD ./* /craft-optical-followup/ 
WORKDIR /craft-optical-followup/
RUN pip install . -r requirements.txt
WORKDIR /
COPY ./config.yaml /.craftutils/config.yaml
RUN mkdir /data
RUN mkdir /param

# CMD ["ls", "-a", "/craft-optical-followup/*"]
WORKDIR /
CMD ["sleep", "infinity"]
