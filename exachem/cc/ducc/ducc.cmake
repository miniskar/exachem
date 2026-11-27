
include(TargetMacros)

set(DUCC_SRCDIR cc/ducc)
set(DUCC_SRCS
    ${DUCC_SRCDIR}/ducc_driver.cpp
    ${DUCC_SRCDIR}/ducc-t_ccsd.cpp
    )

if(USE_NWQSIM)
    # qflow_iris.cpp compiles to nothing unless -DUSE_IRIS is set (see the top-level USE_IRIS option)
    list(APPEND DUCC_SRCS ${DUCC_SRCDIR}/qflow-t_ccsd.cpp ${DUCC_SRCDIR}/qflow_iris.cpp
                          ${DUCC_SRCDIR}/qflow_qasm.cpp)
endif()

set(DUCC_INCLUDES
    ${DUCC_SRCDIR}/ducc-t_ccsd.hpp
    ${DUCC_SRCDIR}/qflow_iris.hpp
    ${DUCC_SRCDIR}/qflow_qasm.hpp
    ${DUCC_SRCDIR}/ducc_print.hpp)
