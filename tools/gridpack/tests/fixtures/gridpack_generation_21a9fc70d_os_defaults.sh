# set scram_arch 
if [ -n "$5" ]; then
    scram_arch=${5}
else
    if [[ $SYSTEM_RELEASE == *"release 6"* ]]; then 
        scram_arch=slc6_amd64_gcc700 
    elif [[ $SYSTEM_RELEASE == *"release 7"* ]]; then 
        scram_arch=slc7_amd64_gcc700 
    else 
        echo "No default scram_arch for current OS!"
        if [ "${BASH_SOURCE[0]}" != "${0}" ]; then return 1; else exit 1; fi        
    fi
fi

#set cmssw 
if [ -n "$6" ]; then
    cmssw_version=${6}
else
    if [[ $SYSTEM_RELEASE == *"release 6"* ]]; then 
        cmssw_version=CMSSW_10_2_24_patch1 
    elif [[ $SYSTEM_RELEASE == *"release 7"* ]]; then 
        cmssw_version=CMSSW_10_6_19 
    else 
        echo "No default CMSSW for current OS!"
        if [ "${BASH_SOURCE[0]}" != "${0}" ]; then return 1; else exit 1; fi        
    fi
fi
 
# jobstep can be 'ALL','CODEGEN', 'INTEGRATE', 'MADSPIN'
