AM_CPPFLAGS = -I${srcdir}/../include

# This is a trick taken from the gst-python automake setup.
# All of the Python scripts will be installed under the exec dir,
# which prevents the module from getting spread across lib and lib64
# on e.g. CentOS.
pkgpythondir = $(pkgpyexecdir)

EXTRA_DIST = sphradiometer.i

BUILT_SOURCES = sphradiometer.py sphradiometer_wrap.c

pkgpython_PYTHON = \
	__init__.py \
	healpix.py \
	hybrid.py \
	ioutils.py \
	plotutils.py \
	RapidLocalization.py \
	sphradiometer.py
pkgpyexec_LTLIBRARIES = _sphradiometer.la _hybrid.la

# Private ctypes library. Keep SIMD and floating-point flags local to this
# kernel; leave architecture selection to the builder.
_hybrid_la_SOURCES = hybrid.c
_hybrid_la_CFLAGS = $(AM_CFLAGS) -O3 -ffast-math -fopenmp-simd
_hybrid_la_LDFLAGS = -module -avoid-version
_hybrid_la_LIBADD = -lm

_sphradiometer_la_SOURCES = sphradiometer_wrap.c
_sphradiometer_la_CPPFLAGS = $(AM_CPPFLAGS) $(PYTHON_CPPFLAGS) $(AX_SWIG_PYTHON_CPPFLAGS) -DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION -DSWIGLAL_HAVE_NPY_ARRAY_WRITEABLE -DSWIGLAL_HAVE_PyArray_SetBaseObject
_sphradiometer_la_CFLAGS = $(AM_CFLAGS) $(OPENMP_CFLAGS) $(PYTHON_CFLAGS) $(AX_SWIG_PYTHON_CFLAGS) $(TCL_CFLAGS) $(LAL_CFLAGS) $(LALSIMULATION_CFLAGS)
_sphradiometer_la_LDFLAGS = -module $(GSL_LIBS) $(FFTW_LIBS) $(TCL_LIBS) $(LAL_LIBS) $(LALSIMULATION_LIBS)
_sphradiometer_la_LIBADD = ../lib/libsphinspiralskymap.la ../lib/libsphradiometer.la

sphradiometer.py sphradiometer_wrap.c : sphradiometer.i ${srcdir}/../include/sphradiometer/*.h
	$(SWIG) $(AX_SWIG_PYTHON_OPT) -I$(SWIG_LIB)/python $(AM_CPPFLAGS) $(shell pkg-config --cflags-only-I lal) $<
