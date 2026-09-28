FROM apache/hadoop:3.4.2@sha256:0f79c18d27a2b15984868a41e245b09c98daa5638b573b4dbd848be650f05635 AS hadoop
FROM eclipse-temurin:11-jre-jammy@sha256:68607af464c53b34d7dd3ee25697d53531ec46a80326be95129346ff74ae6f8f
USER root
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates procps && rm -rf /var/lib/apt/lists/*
COPY --from=hadoop /opt/hadoop /opt/hadoop
ENV HADOOP_HOME=/opt/hadoop HADOOP_MAPRED_HOME=/opt/hadoop HADOOP_COMMON_HOME=/opt/hadoop HADOOP_HDFS_HOME=/opt/hadoop HADOOP_YARN_HOME=/opt/hadoop
ENV PATH=/opt/hadoop/bin:/opt/hadoop/sbin:$PATH
WORKDIR /workspace
COPY scripts/boot.py /workspace/scripts/boot.py
ENTRYPOINT ["python3", "/workspace/scripts/boot.py"]
