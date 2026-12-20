SHLIB_EXT ?= .so

all:
	cd .. && "$(R_HOME)/bin/Rscript" --vanilla tools/build-rust.R --build

clean:
	$(RM) "accelerate$(SHLIB_EXT)"
