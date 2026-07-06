setwd("C:/Users/User/Documents/RJ/treeReg")
#setwd("/Users/jcwu/Documents/！paper/TL_survival/all R codes/real data/real data RData/collection_RData storage")
load("real_data_final_for292.RData")
colnames(dat0)[1] <- "y"
colnames(dat[[1]])[1] <- "y"
colnames(dat[[2]])[1] <- "y"
colnames(dat[[3]])[1] <- "y"
colnames(dat[[4]])[1] <- "y"
colnames(dat[[5]])[1] <- "y"




change_here_varME <- 0.6



#### Real Data Analysis ####

starting_time <- Sys.time()
times <- 1


#varME2<-0.15   ## c(0.25, 0.50, 0.75)
decr_MSE <- 0.95 # c(0.90, 0.95, 0.97, 0.98)
naive_ind = 1  # 1: naive, 0: correction

p_all <- dim(dat0)[2]-1
n0 <- dim(dat0)[1]
n <- 100

analysis_ind = "informative" # c("allsource","informative","target_only") 

store_MSE <- NULL

################################
#### ADD Transfer learning  ####
################################


for(ttt in 1:times){
  
  f_j <- NULL
  IT <- 10  #40
  K <- 5           # number of source dataset
  R <- 4            # CV folds  
  
  MSE1 <- matrix( rep(NA, R) , ncol=1) 
  MSE2 <- matrix( rep(NA, R*IT) , ncol=IT) 
  h_j <- NULL
  
  bbb <- NULL
  aaa <- NULL
  newdata_cv <- NULL
  
  covariates <- dim(dat0)[2]-1
  
  
  #### standardize the data ####
  dat0 <- data.frame(scale(dat0))
  for(k in 1:K){
    dat[[k]] <- data.frame(scale(dat[[k]]))
  }
  
  #### put the sensitivity analysis here ####
  if(naive_ind==0){
    #sen_ind <- seq(0.05, 0.95, by=0.05)
    sen_ind <- seq(0.01, 0.50, by=0.02)
    
    sen_analysis <- NULL
    for(varME_sen in sen_ind){
      
      f_j <- NULL
      
      MSE1 <- matrix( rep(NA, R) , ncol=1) 
      MSE2 <- matrix( rep(NA, R*IT) , ncol=IT) 
      h_j <- NULL
      
      bbb <- NULL
      aaa <- NULL
      newdata_cv <- NULL
      
      
      #### separate target data for CV ####
      cv_ind <- sample(n0, replace=FALSE)
      dat0_R <- NULL
      for(r in 1:R){
        dat0_R[[r]] <- dat0[cv_ind[((r-1)*(n0/R)+1):(r*(n0/R))],]
      }
      
      varME <- varME_sen
      varX <- 1 - varME
      #### Measurement error model ####
      p<-1
      pME<-1
      
      numComp<-3                                    ## number of components in gaussian mixture for X-distribution
      SigmaME<-diag(varME,pME)
      SigmaJ<-array(dim=c(numComp,pME,pME))         
      mu<-array(dim=c(numComp,pME))
      pComp<-array(1/numComp,dim=c(numComp,1))
      for(i in 1:numComp)
      {
        SigmaJ[i,,]<-diag(varX,pME)
        mu[i,]<-rep(0,pME)
      }
      # list required by "gbev" for measurement error model
      meModel<-list(SigmaX=SigmaJ,mu=mu,SigmaME=SigmaME,pComp=pComp,numComp=numComp)
      
      #### use cross validation ####
      
      for(r in 1:R){
        
        dat0_r <- dat0_R[[r]]
        dat0_no_r <- dat0[-(cv_ind[((r-1)*(n0/R)+1):(r*(n0/R))]),]
        n0_no_r <- dim(dat0_no_r)[1]
        
        # here, we use all sources to estimate varME
        
        data <- rbind(dat0_no_r,dat[[1]],dat[[2]],dat[[3]],dat[[4]],dat[[5]])
        
        #### Step 1: fit gbev model for each covariate ####
        
        X_chosen <- NULL
        minMSE <- NULL
        F_t <- rep(0,length(data$y))
        f_j <- NULL
        
        # par(mfrow=c(2,4))
        
        res <- data$y # set initial value
        overall_MSE <- NULL; incr_MSE <- NULL 
        
        t=1
        repeat{
          res <- data$y - F_t
          dat_res <- data.frame(res=res,w1=data[,2],w2=data[,3],x=data[,-c(1,2,3)])
          
          MSE <- NULL; pred <- NULL
          x_hp <- NULL; pred_hp <- NULL
          
          for (k in 1:covariates){
            
            fit<-gbev(res~dat_res[,(k+1)],
                      data=dat_res,
                      measErrorModel=meModel,     
                      method="L2",              ## Squared error loss
                      nboost=100,               ## 1000 boosting iterations
                      lambda=0.4,               ## regularization of regression tree
                      maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
                      mc=2,                     ## number of monte-carlo samples per tree build 
                      minSplit=3,               ## minimum number of obs in node to split
                      minBucket=0,              ## minimum number of obs in nodes
                      sPoints=10,               ## number of sampled candidate split points
                      intermPred=5)             ## increments of iterations to store predictions 
            
            hcv<-cvLoss(object=fit,k=5,random=FALSE,loss="L2")
            hp<-part.dep(object=fit,varIndx=1,firstTree=1,lastTree=hcv$estIter,plt=FALSE,ngrid=(n-1))
            x_hp <- cbind(x_hp, hp$x)
            pred_hp <- cbind(pred_hp, hp$pred)
            #plot(x_hp[,k],pred_hp[,k],type="l", xlab=paste("x_hp",k,sep=""), ylab=paste("pred_hp",k,sep=""))
            
            pred <- cbind( pred, predict_gbev(fit, newdata=dat_res)$pred )
            MSE[k] <- mean((res-pred[,k])^2)
            
          }
          
          #### compute the increment ####
          
          fr <- function(x) {   ## Rosenbrock Banana function
            y  <- res
            yhat <- pred[,which(MSE==min(MSE))]    
            mean( (y - x * yhat)^2 )
          }
          w <- optimize(fr,c(-100,100))$minimum
          
          # change here for transfer learning !! only compute the MSE of target data !!!
          overall_MSE_now <- mean((dat0_no_r$y-(F_t + w * pred[,which(MSE==min(MSE))])[1:n0_no_r] )^2)
          #overall_MSE_now <- mean((data$y-(F_t + w * pred[,which(MSE==min(MSE))]) )^2)
          
          t <- ifelse(t==1, t, ifelse(overall_MSE_now >= (overall_MSE[t-1]*decr_MSE),9999,t) ) # MSE decreases at least 10 %
          if(t==9999)break
          if(t==10)break
          
          #### update term in each iteration ####
          #f <- cbind(f, w * pred[,which(MSE==min(MSE))] )
          #f2 <- cbind(f2, pred[,which(MSE==min(MSE))])
          
          f_j <- cbind( f_j, w * pred[,which(MSE==min(MSE))] ) # including increment (priority!)
          # f_j2[[uuu]] <- cbind( f_j2[[uuu]], pred[,which(MSE==min(MSE))] )   # w/o increment
          
          #### update F_t function ####
          F_t <- F_t + w * pred[,which(MSE==min(MSE))]         # compute the function estimates for next iteration 
          
          overall_MSE[t] <- overall_MSE_now
          incr_MSE[t] <- mean( (res - w * pred[,which(MSE==min(MSE))] )^2 )
          
          X_chosen <- c( X_chosen, which(MSE==min(MSE)) )  # choose the covariate with min(MSE)
          minMSE <- c(minMSE, min(MSE))
          
          t=t+1
        }
        
        #### use interpolation/extrapolation for validation set ####
        
        f_j3 <- matrix(rep(0,(dim(data)[1])*p_all),ncol=p_all)
        for(k in 1:length(X_chosen)){
          f_j3[,X_chosen[k]] <- f_j3[,X_chosen[k]] + f_j[,k]
        }
        
        newdata <- dat0_r[,-1] # only new X
        new_y <- dat0_r[,1]
        
        covariates <- length(unique(X_chosen))
        bb <- matrix(rep(0,(n0-n0_no_r)*p_all),ncol=p_all)
        
        for(k in 1:covariates){
          fc <- approxExtrap(data[,(unique(X_chosen)[k]+1)], f_j3[,(unique(X_chosen)[k])], xout=dat0_r[,(unique(X_chosen)[k]+1)])$y
          bb[, unique(X_chosen)[k]] <- fc
        } ##  (n0/R) * length(unique(X_chosen))  ##
        
        MSE1[r] <- sum( (rowSums(bb)-new_y)^2 )
        
        #### Step 2: use residual to update f_p ####
        
        res <- dat0_no_r$y[1:n0_no_r] - F_t[1:n0_no_r] # compute residual: res=Y-F_t in Step 2
        data2 <- data.frame(res=res[1:n0_no_r],dat0_no_r[,(X_chosen+1)])
        dim(data2)
        
        MSE <- NULL; pred <- NULL
        x_hp <- NULL; pred_hp <- NULL
        f_j2 <- array( rep(NA,(n0_no_r*IT*covariates)), c(n0_no_r, IT, covariates) ) 
        F_t2 <- F_t[1:n0_no_r]
        f_j2_all <- matrix( rep(NA, (n0_no_r*covariates)), ncol=covariates)
        
        for (t in 1:IT){
          for (k in 1:covariates){
            res <- dat0_no_r$y[1:n0_no_r] - F_t2[1:n0_no_r] # compute residual: res=Y-F_t in Step 2
            dat_res <- data.frame(res=res,X=data2[,-1])
            
            fit<-gbev(res~dat_res[,(k+1)],
                      data=dat_res,
                      measErrorModel=meModel,     
                      method="L2",              ## Squared error loss
                      nboost=100,               ## 1000 boosting iterations
                      lambda=0.4,               ## regularization of regression tree
                      maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
                      mc=2,                     ## number of monte-carlo samples per tree build 
                      minSplit=3,               ## minimum number of obs in node to split
                      minBucket=0,              ## minimum number of obs in nodes
                      sPoints=10,               ## number of sampled candidate split points
                      intermPred=5) 
            hcv<-cvLoss(object=fit,k=5,random=FALSE,loss="L2")
            hp<-part.dep(object=fit,varIndx=1,firstTree=1,lastTree=hcv$estIter,plt=FALSE,ngrid=(n-1))
            x_hp <- cbind(x_hp, hp$x)
            pred_hp <- cbind(pred_hp, hp$pred)
            
            pred <- predict_gbev(fit, newdata=dat_res)$pred 
            
            #### compute the increment ####
            fr <- function(x) {   ## Rosenbrock Banana function
              y  <- res
              yhat <- pred    
              mean( (y - x * yhat)^2 )
            }
            w <- optimize(fr,c(-100,100))$minimum
            
            f_j2[ ,t,k] <- w * pred
            #f_j2[ ,t,k] <- cbind( f_j2[, t, k], w * pred ) 
            
            #### update F_t function ####
            F_t2 <- F_t2 + w * pred        # compute the function estimates for next iteration 
          }
          
          
          #### compute predicted MSE for each iteration and compare them ####
          
          h_j <- NULL
          for(k in 1:covariates){
            if(t==1){
              f_j2_all[,k] <- f_j2[,(1:t),k]
            }else if (t > 1){
              f_j2_all[,k] <- rowSums(f_j2[,(1:t),k]) 
            }
            
            aa = f_j3[(1:n0_no_r),unique(X_chosen)[k]]+f_j2_all[,k]
            h_j <- cbind(h_j, aa)
          }
          
          h_j2 <- matrix(rep(0,n0_no_r*p_all),ncol=p_all) # n0_no_r * p_all
          for(k in 1:covariates){
            h_j2[,unique(X_chosen)[k]] <- h_j[,k]
          }
          
          #### use interpolation/extrapolation for validation set ####
          
          newdata <- dat0_r[,-1] # only new X
          new_y <- dat0_r[,1]
          
          aa <- matrix(rep(0,(n0-n0_no_r)*p_all),ncol=p_all)
          
          for(k in 1:covariates){
            fc <- approxExtrap(dat0_no_r[,(unique(X_chosen)[k]+1)], h_j[,k], xout=dat0_r[,(unique(X_chosen)[k]+1)])$y # run approxExtrap!!!
            aa[ , unique(X_chosen)[k]] <- fc
          }
          
          rowSums(aa)
          MSE2[r, t] <- sum( (rowSums(aa)-new_y)^2 )
          
          
        }
        
        bbb[[r]] <- bb
        aaa[[r]] <- aa
        newdata_cv[[r]] <- newdata
      }
      
      
      #### compute the I_MSE and infinity norm for each r=1,...,R ####
      # use newdata
      
      #### CV MSE ####
      cv_MSE <- colSums(MSE2)/n0 # the order is t^th iteration
      cv_MSE
      
      mean_cvMSE <- cv_MSE[IT]
      
      sen_analysis <- rbind(sen_analysis, c(varME_sen, mean_cvMSE))
      
    }
    
    varME_sen <- sen_analysis[which(sen_analysis[,2]==min(sen_analysis[,2])),1]
    
  }else{
    varME_sen <- change_here_varME
  }
  
  varME <- varME_sen # ifelse(naive_ind==1, 0.0000000001, varME_sen)
  varX <- 1 - varME
  
  
  #### Measurement error model ####
  
  p<-1
  pME<-1
  
  numComp<-3                                    ## number of components in gaussian mixture for X-distribution
  SigmaME<-diag(varME,pME)
  SigmaJ<-array(dim=c(numComp,pME,pME))         
  mu<-array(dim=c(numComp,pME))
  pComp<-array(1/numComp,dim=c(numComp,1))
  for(i in 1:numComp)
  {
    SigmaJ[i,,]<-diag(varX,pME)
    mu[i,]<-rep(0,pME)
  }
  # list required by "gbev" for measurement error model
  meModel<-list(SigmaX=SigmaJ,mu=mu,SigmaME=SigmaME,pComp=pComp,numComp=numComp)
  
  
  f_j <- NULL
  
  MSE1 <- matrix( rep(NA, R) , ncol=1) 
  MSE2 <- matrix( rep(NA, R*IT) , ncol=IT) 
  h_j <- NULL
  
  bbb <- NULL
  aaa <- NULL
  newdata_cv <- NULL
  
  
  #### separate target data for CV ####
  set.seed(2025)
  cv_ind <- sample(n0, replace=FALSE)
  dat0_R <- NULL
  for(r in 1:R){
    dat0_R[[r]] <- dat0[cv_ind[((r-1)*(n0/R)+1):(r*(n0/R))],]
  }
  
  #### DO NOT use cross validation: only use the Rth fold as the testing dataset ####
  
  for(r in R){
    
    dat0_r <- dat0_R[[r]]
    dat0_no_r <- dat0[-(cv_ind[((r-1)*(n0/R)+1):(r*(n0/R))]),]
    n0_no_r <- dim(dat0_no_r)[1]
    #### choose informative source dataset ####
    # 先不選informative source，先直接用!
    data <- NULL
    if(analysis_ind=="target_only"){
      data <- dat0_no_r
    }else if(analysis_ind=="informative"){
      data <- rbind(dat0_no_r,dat[[2]],dat[[3]],dat[[4]],dat[[5]])
    }else if(analysis_ind=="allsource"){
      data <- rbind(dat0_no_r,dat[[1]],dat[[2]],dat[[3]],dat[[4]],dat[[5]])
    }
    
    
    #### standardize the variables ####
    data <- as.data.frame(scale(data))
    colnames(data)[1] <- "y"
    dat0_r <- as.data.frame(scale(dat0_r))
    dat0_no_r <- as.data.frame(scale(dat0_no_r))
    colnames(dat0_r)[1] <- "y"; colnames(dat0_no_r)[1] <- "y"
    
    #### Step 1: fit gbev model for each covariate ####
    
    X_chosen <- NULL
    minMSE <- NULL
    F_t <- rep(0,length(data$y))
    f_j <- NULL
    
    # par(mfrow=c(2,4))
    
    res <- data$y # set initial value
    overall_MSE <- NULL; incr_MSE <- NULL 
    
    t=1
    repeat{
      res <- data$y - F_t
      dat_res <- data.frame(res=res,w1=data[,2],w2=data[,3],x=data[,-c(1,2,3)])
      
      MSE <- NULL; pred <- NULL
      x_hp <- NULL; pred_hp <- NULL
      
      for (k in 1:covariates){
        
        fit<-gbev(res~dat_res[,(k+1)],
                  data=dat_res,
                  measErrorModel=meModel,     
                  method="L2",              ## Squared error loss
                  nboost=100,               ## 1000 boosting iterations
                  lambda=0.4,               ## regularization of regression tree
                  maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
                  mc=2,                     ## number of monte-carlo samples per tree build 
                  minSplit=3,               ## minimum number of obs in node to split
                  minBucket=0,              ## minimum number of obs in nodes
                  sPoints=10,               ## number of sampled candidate split points
                  intermPred=5)             ## increments of iterations to store predictions 
        
        hcv<-cvLoss(object=fit,k=5,random=FALSE,loss="L2")
        hp<-part.dep(object=fit,varIndx=1,firstTree=1,lastTree=hcv$estIter,plt=FALSE,ngrid=(n-1))
        x_hp <- cbind(x_hp, hp$x)
        pred_hp <- cbind(pred_hp, hp$pred)
        #plot(x_hp[,k],pred_hp[,k],type="l", xlab=paste("x_hp",k,sep=""), ylab=paste("pred_hp",k,sep=""))
        
        pred <- cbind( pred, predict_gbev(fit, newdata=dat_res)$pred )
        MSE[k] <- mean((res-pred[,k])^2)
        
      }
      
      #### compute the increment ####
      
      fr <- function(x) {   ## Rosenbrock Banana function
        y  <- res
        yhat <- pred[,which(MSE==min(MSE))]    
        mean( (y - x * yhat)^2 )
      }
      w <- optimize(fr,c(-100,100))$minimum
      
      # change here for transfer learning !! only compute the MSE of target data !!!
      overall_MSE_now <- mean((dat0_no_r$y-(F_t + w * pred[,which(MSE==min(MSE))])[1:n0_no_r] )^2)
      #overall_MSE_now <- mean((data$y-(F_t + w * pred[,which(MSE==min(MSE))]) )^2)
      
      t <- ifelse(t==1, t, ifelse(overall_MSE_now >= (overall_MSE[t-1]*decr_MSE),9999,t) ) # MSE decreases at least 10 %
      if(t==9999)break
      if(t==10)break
      
      #### update term in each iteration ####
      #f <- cbind(f, w * pred[,which(MSE==min(MSE))] )
      #f2 <- cbind(f2, pred[,which(MSE==min(MSE))])
      
      f_j <- cbind( f_j, w * pred[,which(MSE==min(MSE))] ) # including increment (priority!)
      # f_j2[[uuu]] <- cbind( f_j2[[uuu]], pred[,which(MSE==min(MSE))] )   # w/o increment
      
      #### update F_t function ####
      F_t <- F_t + w * pred[,which(MSE==min(MSE))]         # compute the function estimates for next iteration 
      
      overall_MSE[t] <- overall_MSE_now
      incr_MSE[t] <- mean( (res - w * pred[,which(MSE==min(MSE))] )^2 )
      
      X_chosen <- c( X_chosen, which(MSE==min(MSE)) )  # choose the covariate with min(MSE)
      minMSE <- c(minMSE, min(MSE))
      
      t=t+1
    }
    
    #### use interpolation/extrapolation for validation set ####
    
    f_j3 <- matrix(rep(0,(dim(data)[1])*p_all),ncol=p_all)
    for(k in 1:length(X_chosen)){
      f_j3[,X_chosen[k]] <- f_j3[,X_chosen[k]] + f_j[,k]
    }
    
    newdata <- dat0_r[,-1] # only new X
    new_y <- dat0_r[,1]
    
    covariates <- length(unique(X_chosen))
    bb <- matrix(rep(0,(n0-n0_no_r)*p_all),ncol=p_all)
    
    for(k in 1:covariates){
      fc <- approxExtrap(data[,(unique(X_chosen)[k]+1)], f_j3[,(unique(X_chosen)[k])], xout=dat0_r[,(unique(X_chosen)[k]+1)])$y
      bb[, unique(X_chosen)[k]] <- fc
    } ##  (n0/R) * length(unique(X_chosen))  ##
    
    MSE1[r] <- sum( (rowSums(bb)-new_y)^2 )
    
    #### Step 2: use residual to update f_p ####
    
    res <- dat0_no_r$y[1:n0_no_r] - F_t[1:n0_no_r] # compute residual: res=Y-F_t in Step 2
    data2 <- data.frame(res=res[1:n0_no_r],dat0_no_r[,(X_chosen+1)])
    dim(data2)
    
    MSE <- NULL; pred <- NULL
    x_hp <- NULL; pred_hp <- NULL
    f_j2 <- array( rep(NA,(n0_no_r*IT*covariates)), c(n0_no_r, IT, covariates) ) 
    F_t2 <- F_t[1:n0_no_r]
    f_j2_all <- matrix( rep(NA, (n0_no_r*covariates)), ncol=covariates)
    
    for (t in 1:IT){
      for (k in 1:covariates){
        res <- dat0_no_r$y[1:n0_no_r] - F_t2[1:n0_no_r] # compute residual: res=Y-F_t in Step 2
        dat_res <- data.frame(res=res,X=data2[,-1])
        
        fit<-gbev(res~dat_res[,(k+1)],
                  data=dat_res,
                  measErrorModel=meModel,     
                  method="L2",              ## Squared error loss
                  nboost=100,               ## 1000 boosting iterations
                  lambda=0.4,               ## regularization of regression tree
                  maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
                  mc=2,                     ## number of monte-carlo samples per tree build 
                  minSplit=3,               ## minimum number of obs in node to split
                  minBucket=0,              ## minimum number of obs in nodes
                  sPoints=10,               ## number of sampled candidate split points
                  intermPred=5) 
        hcv<-cvLoss(object=fit,k=5,random=FALSE,loss="L2")
        hp<-part.dep(object=fit,varIndx=1,firstTree=1,lastTree=hcv$estIter,plt=FALSE,ngrid=(n-1))
        x_hp <- cbind(x_hp, hp$x)
        pred_hp <- cbind(pred_hp, hp$pred)
        
        pred <- predict_gbev(fit, newdata=dat_res)$pred 
        
        #### compute the increment ####
        fr <- function(x) {   ## Rosenbrock Banana function
          y  <- res
          yhat <- pred    
          mean( (y - x * yhat)^2 )
        }
        w <- optimize(fr,c(-100,100))$minimum
        
        f_j2[ ,t,k] <- w * pred
        #f_j2[ ,t,k] <- cbind( f_j2[, t, k], w * pred ) 
        
        #### update F_t function ####
        F_t2 <- F_t2 + w * pred        # compute the function estimates for next iteration 
      }
      
      
      #### compute predicted MSE for each iteration and compare them ####
      
      h_j <- NULL
      for(k in 1:covariates){
        if(t==1){
          f_j2_all[,k] <- f_j2[,(1:t),k]
        }else if (t > 1){
          f_j2_all[,k] <- rowSums(f_j2[,(1:t),k]) 
        }
        
        aa = f_j3[(1:n0_no_r),unique(X_chosen)[k]]+f_j2_all[,k]
        h_j <- cbind(h_j, aa)
      }
      
      h_j2 <- matrix(rep(0,n0_no_r*p_all),ncol=p_all) # n0_no_r * p_all
      for(k in 1:covariates){
        h_j2[,unique(X_chosen)[k]] <- h_j[,k]
      }
      
      #### use interpolation/extrapolation for validation set ####
      
      newdata <- dat0_r[,-1] # only new X
      new_y <- dat0_r[,1]
      
      aa <- matrix(rep(0,(n0-n0_no_r)*p_all),ncol=p_all)
      
      for(k in 1:covariates){
        fc <- approxExtrap(dat0_no_r[,(unique(X_chosen)[k]+1)], h_j[,k], xout=dat0_r[,(unique(X_chosen)[k]+1)])$y # run approxExtrap!!!
        aa[ , unique(X_chosen)[k]] <- fc
      }
      
      rowSums(aa)
      MSE2[r, t] <- sum( (rowSums(aa)-new_y)^2 )
      
      # MSE1 <- c(MSE1, sum((dat0$y-F_t[1:n0])^2))
      # MSE2 <- c(MSE2, sum((dat0$y-F_t2)^2))
    }
    
    
    
    bbb[[r]] <- bb
    aaa[[r]] <- aa
    newdata_cv[[r]] <- newdata
  }
  
  
  #### compute the MSE for r=R ####
  # use newdata
  
  MSE <- MSE2[R, ] / length(new_y) # the order is t^th iteration
  store_MSE <- c(store_MSE, MSE[IT])
  
  # cv_MSE <- colSums(MSE2)/n0 
  # store_cvMSE <- c(store_cvMSE, cv_MSE[IT])
  
}


mean(store_MSE)


ending_time <- Sys.time()
#process_time <- (ending_time - starting_time)/times
process_time <- difftime(ending_time, starting_time, units = "mins")/times



setwd("C:/Users/User/Documents/RJ/treeReg")
save.image(file = paste("REAL_",analysis_ind, "_", decr_MSE, "_", naive_ind, "_", varME, "_testing wo cv_IT=", IT, ".RData", sep="") )

process_time
