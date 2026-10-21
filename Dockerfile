FROM apache/hadoop:3.4.2@sha256:0f79c18d27a2b15984868a41e245b09c98daa5638b573b4dbd848be650f05635 AS hadoop
FROM eclipse-temurin:11-jre-jammy@sha256:68607af464c53b34d7dd3ee25697d53531ec46a80326be95129346ff74ae6f8f
USER root
ENV PIP_BREAK_SYSTEM_PACKAGES=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates procps \
 && pip3 install --no-cache-dir "numpy==2.2.6" "scikit-learn==1.7.2" "joblib==1.6.0" \
 && rm -rf /var/lib/apt/lists/*
COPY --from=hadoop /opt/hadoop /opt/hadoop
ENV HADOOP_HOME=/opt/hadoop HADOOP_MAPRED_HOME=/opt/hadoop HADOOP_COMMON_HOME=/opt/hadoop HADOOP_HDFS_HOME=/opt/hadoop HADOOP_YARN_HOME=/opt/hadoop
ENV PATH=/opt/hadoop/bin:/opt/hadoop/sbin:$PATH
WORKDIR /workspace
COPY scripts/boot.py /workspace/scripts/boot.py
ENTRYPOINT ["python3", "/workspace/scripts/boot.py"]
