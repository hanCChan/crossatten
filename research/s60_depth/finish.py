import sys
import reporting
if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('B','C'):raise ValueError('Choose B or C')
    reporting.all_results(sys.argv[1])
