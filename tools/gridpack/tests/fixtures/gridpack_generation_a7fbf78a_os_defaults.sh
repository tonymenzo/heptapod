# set scram_arch 
if [ -n "$5" ]; then
    scram_arch=${5}
else
    if [[ $SYSTEM_RELEASE == *"release 7"* ]]; then 
        scram_arch=slc7_amd64_gcc10 
    elif [[ $SYSTEM_RELEASE == *"release 8"* ]]; then
        scram_arch=el8_amd64_gcc10
    elif [[ $SYSTEM_RELEASE == *"release 9"* ]]; then
        scram_arch=el9_amd64_gcc11
    else 
        echo "No default scram_arch for current OS!"
        if [ "${BASH_SOURCE[0]}" != "${0}" ]; then return 1; else exit 1; fi        
    fi
fi

#set cmssw 
if [ -n "$6" ]; then
    cmssw_version=${6}
else
    if [[ $SYSTEM_RELEASE == *"release 7"* ]]; then 
        cmssw_version=CMSSW_12_4_8
    elif [[ $SYSTEM_RELEASE == *"release 8"* ]]; then
        cmssw_version=CMSSW_12_4_8
    elif [[ $SYSTEM_RELEASE == *"release 9"* ]]; then
	cmssw_version=CMSSW_13_2_9
    else 
        echo "No default CMSSW for current OS!"
        if [ "${BASH_SOURCE[0]}" != "${0}" ]; then return 1; else exit 1; fi        
    fi
fi
 
# jobstep can be 'ALL','CODEGEN', 'INTEGRATE', 'MADSPIN'
