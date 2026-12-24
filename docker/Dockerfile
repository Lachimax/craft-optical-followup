ARG GIT_BRANCH=development

FROM python:3.15.3
WORKDIR /

# Install the package
ADD https://github.com/Lachimax/craft-optical-followup.git#container /root/craft-optical-followup/
# ADD ./* /craft-optical-followup/ 
WORKDIR /root/craft-optical-followup/
RUN pip install . -r requirements.txt
WORKDIR /root/
COPY ./config.yaml /root/.craftutils/config.yaml
RUN mkdir /root/data
RUN mkdir /root/param

# CMD ["ls", "-a", "/craft-optical-followup/*"]
WORKDIR /root/
CMD ["sleep", "infinity"]
