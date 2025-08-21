FUZDIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

test: test.o
	$(FUZDIR)/test.o

test.o:
	echo $(FUZDIR)
	g++ $(FUZDIR)/test.cpp -o $(FUZDIR)/test.o

clean:
	rm $(FUZDIR)/test.o