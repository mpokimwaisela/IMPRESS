.PHONY: all clean ivf hnsw ivf_client_server

all: ivf hnsw ivf_client_server

ivf:
	$(MAKE) -C ivf

hnsw:
	$(MAKE) -C hnsw

ivf_client_server:
	$(MAKE) -C IVF_CLIENT_SERVER

clean:
	$(MAKE) -C ivf clean
	$(MAKE) -C hnsw clean
	$(MAKE) -C IVF_CLIENT_SERVER clean
