; ModuleID = 'crates/temen-llvm/tests/fixtures/fs_probe.c'
source_filename = "crates/temen-llvm/tests/fixtures/fs_probe.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

@__temen_iface__fs = dso_local local_unnamed_addr constant [319 x i8] c"fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); write: (i64, i64, i64) -> (i64); seek: (i64, i64, i64) -> (i64); close: (i64) -> (i64); remove: (i64, i64) -> (i64); rename: (i64, i64, i64, i64) -> (i64); truncate: (i64, i64) -> (i64); sync: (i64) -> (i64); replace: (i64, i64, i64, i64) -> (i64) }\00", align 16
@.str = private unnamed_addr constant [7 x i8] c"fs.msg\00", align 1
@msg = internal unnamed_addr global ptr null, align 8
@.str.3 = private unnamed_addr constant [2 x i8] c"x\00", align 1
@.str.8 = private unnamed_addr constant [8 x i8] c"rep.txt\00", align 1
@.str.10 = private unnamed_addr constant [10 x i8] c"brand new\00", align 1
@.str.11 = private unnamed_addr constant [2 x i8] c".\00", align 1
@str = private unnamed_addr constant [12 x i8] c"fs probe ok\00", align 1

; Function Attrs: nounwind uwtable
define dso_local noundef i32 @main() local_unnamed_addr #0 {
  %1 = alloca [16 x i8], align 16
  %2 = tail call i32 @__vm_cap_resolve(ptr noundef nonnull @.str, i64 noundef 6) #5
  %3 = icmp slt i32 %2, 0
  br i1 %3, label %301, label %4

4:                                                ; preds = %0
  %5 = tail call i64 @__vm_region_len(i32 noundef %2) #5
  %6 = icmp sgt i64 %5, 0
  br i1 %6, label %7, label %301

7:                                                ; preds = %4
  %8 = tail call i64 @__vm_region_map_any(i32 noundef %2, i64 noundef 0, i64 noundef %5, i32 noundef 3, i32 noundef 1) #5
  %9 = icmp slt i64 %8, 0
  br i1 %9, label %301, label %10

10:                                               ; preds = %7
  %11 = inttoptr i64 %8 to ptr
  store ptr %11, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 104, i8 101, i8 108, i8 108, i8 111, i8 46, i8 116, i8 120>, ptr %11, align 1, !tbaa !9
  %12 = getelementptr i8, ptr %11, i64 8
  store i8 116, ptr %12, align 1, !tbaa !9
  %13 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 26) #5
  %14 = icmp slt i64 %13, 0
  br i1 %14, label %301, label %15

15:                                               ; preds = %10
  %16 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 104, i8 101, i8 108, i8 108, i8 111, i8 44, i8 32, i8 102>, ptr %16, align 1, !tbaa !9
  %17 = getelementptr i8, ptr %16, i64 8
  store i8 115, ptr %17, align 1, !tbaa !9
  %18 = getelementptr i8, ptr %16, i64 9
  store i8 33, ptr %18, align 1, !tbaa !9
  %19 = tail call i64 @__temen_op__fs__write(i64 noundef %13, i64 noundef 0, i64 noundef 10) #5
  %20 = icmp eq i64 %19, 10
  br i1 %20, label %21, label %301

21:                                               ; preds = %15
  %22 = tail call i64 @__temen_op__fs__close(i64 noundef %13) #5
  %23 = icmp eq i64 %22, 0
  br i1 %23, label %24, label %301

24:                                               ; preds = %21
  %25 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 104, i8 101, i8 108, i8 108, i8 111, i8 46, i8 116, i8 120>, ptr %25, align 1, !tbaa !9
  %26 = getelementptr i8, ptr %25, i64 8
  store i8 116, ptr %26, align 1, !tbaa !9
  %27 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %28 = icmp slt i64 %27, 0
  br i1 %28, label %301, label %29

29:                                               ; preds = %24
  %30 = tail call i64 @__temen_op__fs__seek(i64 noundef %27, i64 noundef 2, i64 noundef 0) #5
  %31 = icmp eq i64 %30, 10
  br i1 %31, label %32, label %301

32:                                               ; preds = %29
  %33 = tail call i64 @__temen_op__fs__seek(i64 noundef %27, i64 noundef 0, i64 noundef 7) #5
  %34 = icmp eq i64 %33, 7
  br i1 %34, label %35, label %301

35:                                               ; preds = %32
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %1)
  %36 = tail call i64 @__temen_op__fs__read(i64 noundef %27, i64 noundef 0, i64 noundef 16) #5
  %37 = icmp sgt i64 %36, 0
  br i1 %37, label %38, label %299

38:                                               ; preds = %35
  %39 = load ptr, ptr @msg, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 16 %1, ptr align 1 %39, i64 %36, i1 false), !tbaa !9
  %40 = icmp eq i64 %36, 3
  br i1 %40, label %41, label %299

41:                                               ; preds = %38
  %42 = load i8, ptr %1, align 16, !tbaa !9
  %43 = icmp ne i8 %42, 102
  %44 = getelementptr inbounds i8, ptr %1, i64 1
  %45 = load i8, ptr %44, align 1
  %46 = icmp ne i8 %45, 115
  %47 = select i1 %43, i1 true, i1 %46
  %48 = getelementptr inbounds i8, ptr %1, i64 2
  %49 = load i8, ptr %48, align 2
  %50 = icmp ne i8 %49, 33
  %51 = select i1 %47, i1 true, i1 %50
  br i1 %51, label %299, label %52

52:                                               ; preds = %41
  %53 = tail call i64 @__temen_op__fs__read(i64 noundef %27, i64 noundef 0, i64 noundef 16) #5
  %54 = icmp eq i64 %53, 0
  br i1 %54, label %55, label %299

55:                                               ; preds = %52
  %56 = load ptr, ptr @msg, align 8, !tbaa !5
  store i8 120, ptr %56, align 1, !tbaa !9
  %57 = tail call i64 @__temen_op__fs__write(i64 noundef %27, i64 noundef 0, i64 noundef 1) #5
  %58 = icmp sgt i64 %57, -1
  br i1 %58, label %299, label %59

59:                                               ; preds = %55
  %60 = tail call i64 @__temen_op__fs__close(i64 noundef %27) #5
  %61 = icmp eq i64 %60, 0
  br i1 %61, label %62, label %299

62:                                               ; preds = %59
  %63 = tail call fastcc i64 @fs_rename()
  %64 = icmp eq i64 %63, 0
  br i1 %64, label %65, label %299

65:                                               ; preds = %62
  %66 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 104, i8 101, i8 108, i8 108, i8 111, i8 46, i8 116, i8 120>, ptr %66, align 1, !tbaa !9
  %67 = getelementptr i8, ptr %66, i64 8
  store i8 116, ptr %67, align 1, !tbaa !9
  %68 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %69 = icmp sgt i64 %68, -1
  br i1 %69, label %299, label %70

70:                                               ; preds = %65
  %71 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116, i8 120>, ptr %71, align 1, !tbaa !9
  %72 = getelementptr i8, ptr %71, i64 8
  store i8 116, ptr %72, align 1, !tbaa !9
  %73 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %74 = icmp slt i64 %73, 0
  br i1 %74, label %299, label %75

75:                                               ; preds = %70
  %76 = tail call i64 @__temen_op__fs__close(i64 noundef %73) #5
  %77 = icmp eq i64 %76, 0
  br i1 %77, label %78, label %299

78:                                               ; preds = %75
  %79 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116, i8 120>, ptr %79, align 1, !tbaa !9
  %80 = getelementptr i8, ptr %79, i64 8
  store i8 116, ptr %80, align 1, !tbaa !9
  %81 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 20) #5
  %82 = icmp slt i64 %81, 0
  br i1 %82, label %299, label %83

83:                                               ; preds = %78
  %84 = load ptr, ptr @msg, align 8, !tbaa !5
  store i8 43, ptr %84, align 1, !tbaa !9
  %85 = getelementptr i8, ptr %84, i64 1
  store i8 43, ptr %85, align 1, !tbaa !9
  %86 = tail call i64 @__temen_op__fs__write(i64 noundef %81, i64 noundef 0, i64 noundef 2) #5
  %87 = icmp eq i64 %86, 2
  br i1 %87, label %88, label %299

88:                                               ; preds = %83
  %89 = tail call i64 @__temen_op__fs__close(i64 noundef %81) #5
  %90 = icmp eq i64 %89, 0
  br i1 %90, label %91, label %299

91:                                               ; preds = %88
  %92 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116, i8 120>, ptr %92, align 1, !tbaa !9
  %93 = getelementptr i8, ptr %92, i64 8
  store i8 116, ptr %93, align 1, !tbaa !9
  %94 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %95 = tail call i64 @__temen_op__fs__seek(i64 noundef %94, i64 noundef 2, i64 noundef 0) #5
  %96 = icmp eq i64 %95, 12
  br i1 %96, label %97, label %299

97:                                               ; preds = %91
  %98 = tail call i64 @__temen_op__fs__close(i64 noundef %94) #5
  %99 = icmp eq i64 %98, 0
  br i1 %99, label %100, label %299

100:                                              ; preds = %97
  %101 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116, i8 120>, ptr %101, align 1, !tbaa !9
  %102 = getelementptr i8, ptr %101, i64 8
  store i8 116, ptr %102, align 1, !tbaa !9
  %103 = tail call i64 @__temen_op__fs__remove(i64 noundef 0, i64 noundef 9) #5
  %104 = icmp eq i64 %103, 0
  br i1 %104, label %105, label %299

105:                                              ; preds = %100
  %106 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116, i8 120>, ptr %106, align 1, !tbaa !9
  %107 = getelementptr i8, ptr %106, i64 8
  store i8 116, ptr %107, align 1, !tbaa !9
  %108 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %109 = icmp sgt i64 %108, -1
  br i1 %109, label %299, label %110

110:                                              ; preds = %105
  %111 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116, i8 120>, ptr %111, align 1, !tbaa !9
  %112 = getelementptr i8, ptr %111, i64 8
  store i8 116, ptr %112, align 1, !tbaa !9
  %113 = tail call i64 @__temen_op__fs__remove(i64 noundef 0, i64 noundef 9) #5
  %114 = icmp sgt i64 %113, -1
  br i1 %114, label %299, label %115

115:                                              ; preds = %110
  %116 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 116, i8 114, i8 117, i8 110, i8 99, i8 46, i8 116, i8 120>, ptr %116, align 1, !tbaa !9
  %117 = getelementptr i8, ptr %116, i64 8
  store i8 116, ptr %117, align 1, !tbaa !9
  %118 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 27) #5
  %119 = icmp slt i64 %118, 0
  br i1 %119, label %299, label %120

120:                                              ; preds = %115
  %121 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 48, i8 49, i8 50, i8 51, i8 52, i8 53, i8 54, i8 55>, ptr %121, align 1, !tbaa !9
  %122 = getelementptr i8, ptr %121, i64 8
  store i8 56, ptr %122, align 1, !tbaa !9
  %123 = getelementptr i8, ptr %121, i64 9
  store i8 57, ptr %123, align 1, !tbaa !9
  %124 = tail call i64 @__temen_op__fs__write(i64 noundef %118, i64 noundef 0, i64 noundef 10) #5
  %125 = icmp eq i64 %124, 10
  br i1 %125, label %126, label %299

126:                                              ; preds = %120
  %127 = tail call i64 @__temen_op__fs__truncate(i64 noundef %118, i64 noundef 4) #5
  %128 = icmp eq i64 %127, 0
  br i1 %128, label %129, label %299

129:                                              ; preds = %126
  %130 = tail call i64 @__temen_op__fs__sync(i64 noundef %118) #5
  %131 = icmp eq i64 %130, 0
  br i1 %131, label %132, label %299

132:                                              ; preds = %129
  %133 = tail call i64 @__temen_op__fs__seek(i64 noundef %118, i64 noundef 2, i64 noundef 0) #5
  %134 = icmp eq i64 %133, 4
  br i1 %134, label %135, label %299

135:                                              ; preds = %132
  %136 = tail call i64 @__temen_op__fs__truncate(i64 noundef %118, i64 noundef 6) #5
  %137 = icmp eq i64 %136, 0
  br i1 %137, label %138, label %299

138:                                              ; preds = %135
  %139 = tail call i64 @__temen_op__fs__seek(i64 noundef %118, i64 noundef 0, i64 noundef 3) #5
  %140 = icmp eq i64 %139, 3
  br i1 %140, label %141, label %299

141:                                              ; preds = %138
  %142 = tail call i64 @__temen_op__fs__read(i64 noundef %118, i64 noundef 0, i64 noundef 16) #5
  %143 = icmp sgt i64 %142, 0
  br i1 %143, label %144, label %299

144:                                              ; preds = %141
  %145 = load ptr, ptr @msg, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 16 %1, ptr align 1 %145, i64 %142, i1 false), !tbaa !9
  %146 = icmp eq i64 %142, 3
  br i1 %146, label %147, label %299

147:                                              ; preds = %144
  %148 = load i8, ptr %1, align 16
  %149 = icmp ne i8 %148, 51
  %150 = getelementptr inbounds i8, ptr %1, i64 1
  %151 = load i8, ptr %150, align 1
  %152 = icmp ne i8 %151, 0
  %153 = select i1 %149, i1 true, i1 %152
  %154 = getelementptr inbounds i8, ptr %1, i64 2
  %155 = load i8, ptr %154, align 2
  %156 = icmp ne i8 %155, 0
  %157 = select i1 %153, i1 true, i1 %156
  br i1 %157, label %299, label %158

158:                                              ; preds = %147
  %159 = tail call i64 @__temen_op__fs__close(i64 noundef %118) #5
  %160 = icmp eq i64 %159, 0
  br i1 %160, label %161, label %299

161:                                              ; preds = %158
  %162 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 116, i8 114, i8 117, i8 110, i8 99, i8 46, i8 116, i8 120>, ptr %162, align 1, !tbaa !9
  %163 = getelementptr i8, ptr %162, i64 8
  store i8 116, ptr %163, align 1, !tbaa !9
  %164 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %165 = icmp slt i64 %164, 0
  br i1 %165, label %299, label %166

166:                                              ; preds = %161
  %167 = tail call i64 @__temen_op__fs__truncate(i64 noundef %164, i64 noundef 0) #5
  %168 = icmp sgt i64 %167, -1
  br i1 %168, label %299, label %169

169:                                              ; preds = %166
  %170 = tail call i64 @__temen_op__fs__close(i64 noundef %164) #5
  %171 = icmp eq i64 %170, 0
  br i1 %171, label %172, label %299

172:                                              ; preds = %169
  %173 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 116, i8 114, i8 117, i8 110, i8 99, i8 46, i8 116, i8 120>, ptr %173, align 1, !tbaa !9
  %174 = getelementptr i8, ptr %173, i64 8
  store i8 116, ptr %174, align 1, !tbaa !9
  %175 = tail call i64 @__temen_op__fs__remove(i64 noundef 0, i64 noundef 9) #5
  %176 = icmp eq i64 %175, 0
  br i1 %176, label %177, label %299

177:                                              ; preds = %172
  %178 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 114, i8 101, i8 112, i8 46>, ptr %178, align 1, !tbaa !9
  %179 = getelementptr i8, ptr %178, i64 4
  store i8 116, ptr %179, align 1, !tbaa !9
  %180 = getelementptr i8, ptr %178, i64 5
  store i8 120, ptr %180, align 1, !tbaa !9
  %181 = getelementptr i8, ptr %178, i64 6
  store i8 116, ptr %181, align 1, !tbaa !9
  %182 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 7, i64 noundef 26) #5
  %183 = icmp slt i64 %182, 0
  br i1 %183, label %299, label %184

184:                                              ; preds = %177
  %185 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 111, i8 108, i8 100, i8 33>, ptr %185, align 1, !tbaa !9
  %186 = tail call i64 @__temen_op__fs__write(i64 noundef %182, i64 noundef 0, i64 noundef 4) #5
  %187 = icmp eq i64 %186, 4
  br i1 %187, label %188, label %299

188:                                              ; preds = %184
  %189 = tail call i64 @__temen_op__fs__close(i64 noundef %182) #5
  %190 = icmp eq i64 %189, 0
  br i1 %190, label %191, label %299

191:                                              ; preds = %188
  %192 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 114, i8 101, i8 112, i8 46>, ptr %192, align 1, !tbaa !9
  %193 = getelementptr i8, ptr %192, i64 4
  store i8 116, ptr %193, align 1, !tbaa !9
  %194 = getelementptr i8, ptr %192, i64 5
  store i8 120, ptr %194, align 1, !tbaa !9
  %195 = getelementptr i8, ptr %192, i64 6
  store i8 116, ptr %195, align 1, !tbaa !9
  %196 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 7, i64 noundef 1) #5
  %197 = icmp slt i64 %196, 0
  br i1 %197, label %299, label %198

198:                                              ; preds = %191
  %199 = tail call fastcc i64 @fs_replace(ptr noundef nonnull @.str.8, i64 noundef 7, ptr noundef nonnull @.str.10, i64 noundef 9)
  %200 = icmp eq i64 %199, 0
  br i1 %200, label %201, label %299

201:                                              ; preds = %198
  %202 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 114, i8 101, i8 112, i8 46>, ptr %202, align 1, !tbaa !9
  %203 = getelementptr i8, ptr %202, i64 4
  store i8 116, ptr %203, align 1, !tbaa !9
  %204 = getelementptr i8, ptr %202, i64 5
  store i8 120, ptr %204, align 1, !tbaa !9
  %205 = getelementptr i8, ptr %202, i64 6
  store i8 116, ptr %205, align 1, !tbaa !9
  %206 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 7, i64 noundef 1) #5
  %207 = tail call i64 @__temen_op__fs__read(i64 noundef %206, i64 noundef 0, i64 noundef 16) #5
  %208 = icmp sgt i64 %207, 0
  br i1 %208, label %209, label %299

209:                                              ; preds = %201
  %210 = load ptr, ptr @msg, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 16 %1, ptr align 1 %210, i64 %207, i1 false), !tbaa !9
  %211 = load i8, ptr %1, align 16
  %212 = icmp ne i8 %211, 98
  %213 = icmp ne i64 %207, 9
  %214 = select i1 %213, i1 true, i1 %212
  %215 = getelementptr inbounds i8, ptr %1, i64 8
  %216 = load i8, ptr %215, align 8
  %217 = icmp ne i8 %216, 119
  %218 = select i1 %214, i1 true, i1 %217
  br i1 %218, label %299, label %219

219:                                              ; preds = %209
  %220 = tail call i64 @__temen_op__fs__close(i64 noundef %206) #5
  %221 = icmp eq i64 %220, 0
  br i1 %221, label %222, label %299

222:                                              ; preds = %219
  %223 = tail call i64 @__temen_op__fs__read(i64 noundef %196, i64 noundef 0, i64 noundef 16) #5
  %224 = icmp sgt i64 %223, 0
  br i1 %224, label %225, label %299

225:                                              ; preds = %222
  %226 = load ptr, ptr @msg, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 16 %1, ptr align 1 %226, i64 %223, i1 false), !tbaa !9
  %227 = load i8, ptr %1, align 16
  %228 = icmp ne i8 %227, 111
  %229 = icmp ne i64 %223, 4
  %230 = select i1 %229, i1 true, i1 %228
  %231 = getelementptr inbounds i8, ptr %1, i64 3
  %232 = load i8, ptr %231, align 1
  %233 = icmp ne i8 %232, 33
  %234 = select i1 %230, i1 true, i1 %233
  br i1 %234, label %299, label %235

235:                                              ; preds = %225
  %236 = tail call i64 @__temen_op__fs__close(i64 noundef %196) #5
  %237 = icmp eq i64 %236, 0
  br i1 %237, label %238, label %299

238:                                              ; preds = %235
  %239 = tail call fastcc i64 @fs_replace(ptr noundef nonnull @.str.11, i64 noundef 1, ptr noundef nonnull @.str.3, i64 noundef 1)
  %240 = icmp eq i64 %239, -21
  br i1 %240, label %241, label %299

241:                                              ; preds = %238
  %242 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 114, i8 101, i8 112, i8 46>, ptr %242, align 1, !tbaa !9
  %243 = getelementptr i8, ptr %242, i64 4
  store i8 116, ptr %243, align 1, !tbaa !9
  %244 = getelementptr i8, ptr %242, i64 5
  store i8 120, ptr %244, align 1, !tbaa !9
  %245 = getelementptr i8, ptr %242, i64 6
  store i8 116, ptr %245, align 1, !tbaa !9
  %246 = tail call i64 @__temen_op__fs__remove(i64 noundef 0, i64 noundef 7) #5
  %247 = icmp eq i64 %246, 0
  br i1 %247, label %248, label %299

248:                                              ; preds = %241
  %249 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 46, i8 46, i8 47, i8 101, i8 115, i8 99, i8 97, i8 112>, ptr %249, align 1, !tbaa !9
  %250 = getelementptr i8, ptr %249, i64 8
  store i8 101, ptr %250, align 1, !tbaa !9
  %251 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 18) #5
  %252 = icmp sgt i64 %251, -1
  br i1 %252, label %299, label %253

253:                                              ; preds = %248
  %254 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 47, i8 101, i8 116, i8 99, i8 47, i8 112, i8 97, i8 115>, ptr %254, align 1, !tbaa !9
  %255 = getelementptr i8, ptr %254, i64 8
  store i8 115, ptr %255, align 1, !tbaa !9
  %256 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 9, i64 noundef 1) #5
  %257 = icmp sgt i64 %256, -1
  br i1 %257, label %299, label %258

258:                                              ; preds = %253
  %259 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 97, i8 47, i8 46, i8 46, i8 47, i8 98, i8 46, i8 116>, ptr %259, align 1, !tbaa !9
  %260 = getelementptr i8, ptr %259, i64 8
  store i8 120, ptr %260, align 1, !tbaa !9
  %261 = getelementptr i8, ptr %259, i64 9
  store i8 116, ptr %261, align 1, !tbaa !9
  %262 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 10, i64 noundef 18) #5
  %263 = icmp sgt i64 %262, -1
  br i1 %263, label %299, label %264

264:                                              ; preds = %258
  %265 = load ptr, ptr @msg, align 8, !tbaa !5
  store <8 x i8> <i8 115, i8 101, i8 101, i8 100, i8 46, i8 116, i8 120, i8 116>, ptr %265, align 1, !tbaa !9
  %266 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 8, i64 noundef 1) #5
  %267 = icmp sgt i64 %266, -1
  br i1 %267, label %268, label %297

268:                                              ; preds = %264
  %269 = tail call i64 @__temen_op__fs__read(i64 noundef %266, i64 noundef 0, i64 noundef 16) #5
  %270 = icmp sgt i64 %269, 0
  br i1 %270, label %271, label %299

271:                                              ; preds = %268
  %272 = load ptr, ptr @msg, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 16 %1, ptr align 1 %272, i64 %269, i1 false), !tbaa !9
  %273 = icmp eq i64 %269, 4
  br i1 %273, label %274, label %299

274:                                              ; preds = %271
  %275 = load <4 x i8>, ptr %1, align 16
  %276 = freeze <4 x i8> %275
  %277 = bitcast <4 x i8> %276 to i32
  %278 = icmp eq i32 %277, 1145390419
  br i1 %278, label %279, label %299

279:                                              ; preds = %274
  %280 = tail call i64 @__temen_op__fs__close(i64 noundef %266) #5
  %281 = icmp eq i64 %280, 0
  br i1 %281, label %282, label %299

282:                                              ; preds = %279
  %283 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 111, i8 117, i8 116, i8 46>, ptr %283, align 1, !tbaa !9
  %284 = getelementptr i8, ptr %283, i64 4
  store i8 116, ptr %284, align 1, !tbaa !9
  %285 = getelementptr i8, ptr %283, i64 5
  store i8 120, ptr %285, align 1, !tbaa !9
  %286 = getelementptr i8, ptr %283, i64 6
  store i8 116, ptr %286, align 1, !tbaa !9
  %287 = tail call i64 @__temen_op__fs__open(i64 noundef 0, i64 noundef 7, i64 noundef 26) #5
  %288 = icmp slt i64 %287, 0
  br i1 %288, label %299, label %289

289:                                              ; preds = %282
  %290 = load ptr, ptr @msg, align 8, !tbaa !5
  store <4 x i8> <i8 71, i8 85, i8 69, i8 83>, ptr %290, align 1, !tbaa !9
  %291 = getelementptr i8, ptr %290, i64 4
  store i8 84, ptr %291, align 1, !tbaa !9
  %292 = tail call i64 @__temen_op__fs__write(i64 noundef %287, i64 noundef 0, i64 noundef 5) #5
  %293 = icmp eq i64 %292, 5
  br i1 %293, label %294, label %299

294:                                              ; preds = %289
  %295 = tail call i64 @__temen_op__fs__close(i64 noundef %287) #5
  %296 = icmp eq i64 %295, 0
  br i1 %296, label %297, label %299

297:                                              ; preds = %294, %264
  %298 = tail call i32 @puts(ptr nonnull dereferenceable(1) @str)
  br label %299

299:                                              ; preds = %52, %222, %201, %268, %141, %35, %297, %191, %198, %209, %219, %225, %235, %238, %241, %248, %253, %258, %271, %274, %279, %282, %289, %294, %188, %184, %177, %172, %169, %166, %161, %158, %147, %144, %138, %135, %132, %129, %126, %120, %115, %110, %105, %100, %97, %91, %88, %83, %78, %75, %70, %65, %62, %59, %55, %41, %38
  %300 = phi i32 [ 8, %38 ], [ 9, %41 ], [ 11, %55 ], [ 12, %59 ], [ 13, %62 ], [ 14, %65 ], [ 15, %70 ], [ 16, %75 ], [ 17, %78 ], [ 18, %83 ], [ 19, %88 ], [ 20, %91 ], [ 21, %97 ], [ 22, %100 ], [ 23, %105 ], [ 24, %110 ], [ 34, %115 ], [ 35, %120 ], [ 36, %126 ], [ 37, %129 ], [ 38, %132 ], [ 39, %135 ], [ 40, %138 ], [ 41, %144 ], [ 42, %147 ], [ 43, %158 ], [ 44, %161 ], [ 45, %166 ], [ 46, %169 ], [ 47, %172 ], [ 48, %177 ], [ 49, %184 ], [ 50, %188 ], [ 0, %297 ], [ 51, %191 ], [ 52, %198 ], [ 53, %209 ], [ 54, %219 ], [ 55, %225 ], [ 56, %235 ], [ 57, %238 ], [ 58, %241 ], [ 25, %248 ], [ 26, %253 ], [ 27, %258 ], [ 28, %271 ], [ 29, %274 ], [ 30, %279 ], [ 31, %282 ], [ 32, %289 ], [ 33, %294 ], [ 8, %35 ], [ 41, %141 ], [ 28, %268 ], [ 53, %201 ], [ 55, %222 ], [ 10, %52 ]
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %1)
  br label %301

301:                                              ; preds = %4, %7, %32, %29, %24, %21, %15, %10, %299, %0
  %302 = phi i32 [ 1, %0 ], [ 1, %7 ], [ %300, %299 ], [ 2, %10 ], [ 3, %15 ], [ 4, %21 ], [ 5, %24 ], [ 6, %29 ], [ 7, %32 ], [ 1, %4 ]
  ret i32 %302
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare i32 @__vm_cap_resolve(ptr noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__vm_region_len(i32 noundef) local_unnamed_addr #2

declare i64 @__vm_region_map_any(i32 noundef, i64 noundef, i64 noundef, i32 noundef, i32 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__close(i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__seek(i64 noundef, i64 noundef, i64 noundef) local_unnamed_addr #2

; Function Attrs: nounwind uwtable
define internal fastcc i64 @fs_rename() unnamed_addr #0 {
  %1 = load ptr, ptr @msg, align 8, !tbaa !5
  store <16 x i8> <i8 104, i8 101, i8 108, i8 108, i8 111, i8 46, i8 116, i8 120, i8 116, i8 119, i8 111, i8 114, i8 108, i8 100, i8 46, i8 116>, ptr %1, align 1, !tbaa !9
  %2 = getelementptr i8, ptr %1, i64 16
  store i8 120, ptr %2, align 1, !tbaa !9
  %3 = getelementptr i8, ptr %1, i64 17
  store i8 116, ptr %3, align 1, !tbaa !9
  %4 = tail call i64 @__temen_op__fs__rename(i64 noundef 0, i64 noundef 9, i64 noundef 9, i64 noundef 9) #5
  ret i64 %4
}

declare i64 @__temen_op__fs__truncate(i64 noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__sync(i64 noundef) local_unnamed_addr #2

; Function Attrs: nounwind uwtable
define internal fastcc i64 @fs_replace(ptr nocapture noundef readonly %0, i64 noundef %1, ptr nocapture noundef readonly %2, i64 noundef %3) unnamed_addr #0 {
  %5 = ptrtoint ptr %2 to i64
  %6 = icmp sgt i64 %1, 0
  br i1 %6, label %7, label %82

7:                                                ; preds = %4
  %8 = ptrtoint ptr %0 to i64
  %9 = load ptr, ptr @msg, align 8, !tbaa !5
  %10 = icmp ult i64 %1, 8
  %11 = ptrtoint ptr %9 to i64
  %12 = sub i64 %11, %8
  %13 = icmp ult i64 %12, 32
  %14 = select i1 %10, i1 true, i1 %13
  br i1 %14, label %46, label %15

15:                                               ; preds = %7
  %16 = icmp ult i64 %1, 32
  br i1 %16, label %34, label %17

17:                                               ; preds = %15
  %18 = and i64 %1, 9223372036854775776
  br label %19

19:                                               ; preds = %19, %17
  %20 = phi i64 [ 0, %17 ], [ %27, %19 ]
  %21 = getelementptr inbounds i8, ptr %0, i64 %20
  %22 = getelementptr inbounds i8, ptr %21, i64 16
  %23 = load <16 x i8>, ptr %21, align 1, !tbaa !9
  %24 = load <16 x i8>, ptr %22, align 1, !tbaa !9
  %25 = getelementptr i8, ptr %9, i64 %20
  %26 = getelementptr i8, ptr %25, i64 16
  store <16 x i8> %23, ptr %25, align 1, !tbaa !9
  store <16 x i8> %24, ptr %26, align 1, !tbaa !9
  %27 = add nuw i64 %20, 32
  %28 = icmp eq i64 %27, %18
  br i1 %28, label %29, label %19, !llvm.loop !10

29:                                               ; preds = %19
  %30 = icmp eq i64 %18, %1
  br i1 %30, label %82, label %31

31:                                               ; preds = %29
  %32 = and i64 %1, 24
  %33 = icmp eq i64 %32, 0
  br i1 %33, label %46, label %34

34:                                               ; preds = %15, %31
  %35 = phi i64 [ %18, %31 ], [ 0, %15 ]
  %36 = and i64 %1, 9223372036854775800
  br label %37

37:                                               ; preds = %37, %34
  %38 = phi i64 [ %35, %34 ], [ %42, %37 ]
  %39 = getelementptr inbounds i8, ptr %0, i64 %38
  %40 = load <8 x i8>, ptr %39, align 1, !tbaa !9
  %41 = getelementptr i8, ptr %9, i64 %38
  store <8 x i8> %40, ptr %41, align 1, !tbaa !9
  %42 = add nuw i64 %38, 8
  %43 = icmp eq i64 %42, %36
  br i1 %43, label %44, label %37, !llvm.loop !14

44:                                               ; preds = %37
  %45 = icmp eq i64 %36, %1
  br i1 %45, label %82, label %46

46:                                               ; preds = %7, %31, %44
  %47 = phi i64 [ 0, %7 ], [ %18, %31 ], [ %36, %44 ]
  %48 = and i64 %1, 3
  %49 = icmp eq i64 %48, 0
  br i1 %49, label %59, label %50

50:                                               ; preds = %46, %50
  %51 = phi i64 [ %56, %50 ], [ %47, %46 ]
  %52 = phi i64 [ %57, %50 ], [ 0, %46 ]
  %53 = getelementptr inbounds i8, ptr %0, i64 %51
  %54 = load i8, ptr %53, align 1, !tbaa !9
  %55 = getelementptr i8, ptr %9, i64 %51
  store i8 %54, ptr %55, align 1, !tbaa !9
  %56 = add nuw nsw i64 %51, 1
  %57 = add i64 %52, 1
  %58 = icmp eq i64 %57, %48
  br i1 %58, label %59, label %50, !llvm.loop !15

59:                                               ; preds = %50, %46
  %60 = phi i64 [ %47, %46 ], [ %56, %50 ]
  %61 = sub nsw i64 %47, %1
  %62 = icmp ugt i64 %61, -4
  br i1 %62, label %82, label %63

63:                                               ; preds = %59, %63
  %64 = phi i64 [ %80, %63 ], [ %60, %59 ]
  %65 = getelementptr inbounds i8, ptr %0, i64 %64
  %66 = load i8, ptr %65, align 1, !tbaa !9
  %67 = getelementptr i8, ptr %9, i64 %64
  store i8 %66, ptr %67, align 1, !tbaa !9
  %68 = add nuw nsw i64 %64, 1
  %69 = getelementptr inbounds i8, ptr %0, i64 %68
  %70 = load i8, ptr %69, align 1, !tbaa !9
  %71 = getelementptr i8, ptr %9, i64 %68
  store i8 %70, ptr %71, align 1, !tbaa !9
  %72 = add nuw nsw i64 %64, 2
  %73 = getelementptr inbounds i8, ptr %0, i64 %72
  %74 = load i8, ptr %73, align 1, !tbaa !9
  %75 = getelementptr i8, ptr %9, i64 %72
  store i8 %74, ptr %75, align 1, !tbaa !9
  %76 = add nuw nsw i64 %64, 3
  %77 = getelementptr inbounds i8, ptr %0, i64 %76
  %78 = load i8, ptr %77, align 1, !tbaa !9
  %79 = getelementptr i8, ptr %9, i64 %76
  store i8 %78, ptr %79, align 1, !tbaa !9
  %80 = add nuw nsw i64 %64, 4
  %81 = icmp eq i64 %80, %1
  br i1 %81, label %82, label %63, !llvm.loop !17

82:                                               ; preds = %59, %63, %29, %44, %4
  %83 = icmp sgt i64 %3, 0
  br i1 %83, label %84, label %160

84:                                               ; preds = %82
  %85 = load ptr, ptr @msg, align 8, !tbaa !5
  %86 = getelementptr i8, ptr %85, i64 %1
  %87 = icmp ult i64 %3, 8
  br i1 %87, label %124, label %88

88:                                               ; preds = %84
  %89 = ptrtoint ptr %85 to i64
  %90 = add i64 %89, %1
  %91 = sub i64 %90, %5
  %92 = icmp ult i64 %91, 32
  br i1 %92, label %124, label %93

93:                                               ; preds = %88
  %94 = icmp ult i64 %3, 32
  br i1 %94, label %112, label %95

95:                                               ; preds = %93
  %96 = and i64 %3, 9223372036854775776
  br label %97

97:                                               ; preds = %97, %95
  %98 = phi i64 [ 0, %95 ], [ %105, %97 ]
  %99 = getelementptr inbounds i8, ptr %2, i64 %98
  %100 = getelementptr inbounds i8, ptr %99, i64 16
  %101 = load <16 x i8>, ptr %99, align 1, !tbaa !9
  %102 = load <16 x i8>, ptr %100, align 1, !tbaa !9
  %103 = getelementptr i8, ptr %86, i64 %98
  %104 = getelementptr i8, ptr %103, i64 16
  store <16 x i8> %101, ptr %103, align 1, !tbaa !9
  store <16 x i8> %102, ptr %104, align 1, !tbaa !9
  %105 = add nuw i64 %98, 32
  %106 = icmp eq i64 %105, %96
  br i1 %106, label %107, label %97, !llvm.loop !18

107:                                              ; preds = %97
  %108 = icmp eq i64 %96, %3
  br i1 %108, label %160, label %109

109:                                              ; preds = %107
  %110 = and i64 %3, 24
  %111 = icmp eq i64 %110, 0
  br i1 %111, label %124, label %112

112:                                              ; preds = %93, %109
  %113 = phi i64 [ %96, %109 ], [ 0, %93 ]
  %114 = and i64 %3, 9223372036854775800
  br label %115

115:                                              ; preds = %115, %112
  %116 = phi i64 [ %113, %112 ], [ %120, %115 ]
  %117 = getelementptr inbounds i8, ptr %2, i64 %116
  %118 = load <8 x i8>, ptr %117, align 1, !tbaa !9
  %119 = getelementptr i8, ptr %86, i64 %116
  store <8 x i8> %118, ptr %119, align 1, !tbaa !9
  %120 = add nuw i64 %116, 8
  %121 = icmp eq i64 %120, %114
  br i1 %121, label %122, label %115, !llvm.loop !19

122:                                              ; preds = %115
  %123 = icmp eq i64 %114, %3
  br i1 %123, label %160, label %124

124:                                              ; preds = %88, %84, %109, %122
  %125 = phi i64 [ 0, %84 ], [ 0, %88 ], [ %96, %109 ], [ %114, %122 ]
  %126 = and i64 %3, 3
  %127 = icmp eq i64 %126, 0
  br i1 %127, label %137, label %128

128:                                              ; preds = %124, %128
  %129 = phi i64 [ %134, %128 ], [ %125, %124 ]
  %130 = phi i64 [ %135, %128 ], [ 0, %124 ]
  %131 = getelementptr inbounds i8, ptr %2, i64 %129
  %132 = load i8, ptr %131, align 1, !tbaa !9
  %133 = getelementptr i8, ptr %86, i64 %129
  store i8 %132, ptr %133, align 1, !tbaa !9
  %134 = add nuw nsw i64 %129, 1
  %135 = add i64 %130, 1
  %136 = icmp eq i64 %135, %126
  br i1 %136, label %137, label %128, !llvm.loop !20

137:                                              ; preds = %128, %124
  %138 = phi i64 [ %125, %124 ], [ %134, %128 ]
  %139 = sub nsw i64 %125, %3
  %140 = icmp ugt i64 %139, -4
  br i1 %140, label %160, label %141

141:                                              ; preds = %137, %141
  %142 = phi i64 [ %158, %141 ], [ %138, %137 ]
  %143 = getelementptr inbounds i8, ptr %2, i64 %142
  %144 = load i8, ptr %143, align 1, !tbaa !9
  %145 = getelementptr i8, ptr %86, i64 %142
  store i8 %144, ptr %145, align 1, !tbaa !9
  %146 = add nuw nsw i64 %142, 1
  %147 = getelementptr inbounds i8, ptr %2, i64 %146
  %148 = load i8, ptr %147, align 1, !tbaa !9
  %149 = getelementptr i8, ptr %86, i64 %146
  store i8 %148, ptr %149, align 1, !tbaa !9
  %150 = add nuw nsw i64 %142, 2
  %151 = getelementptr inbounds i8, ptr %2, i64 %150
  %152 = load i8, ptr %151, align 1, !tbaa !9
  %153 = getelementptr i8, ptr %86, i64 %150
  store i8 %152, ptr %153, align 1, !tbaa !9
  %154 = add nuw nsw i64 %142, 3
  %155 = getelementptr inbounds i8, ptr %2, i64 %154
  %156 = load i8, ptr %155, align 1, !tbaa !9
  %157 = getelementptr i8, ptr %86, i64 %154
  store i8 %156, ptr %157, align 1, !tbaa !9
  %158 = add nuw nsw i64 %142, 4
  %159 = icmp eq i64 %158, %3
  br i1 %159, label %160, label %141, !llvm.loop !21

160:                                              ; preds = %137, %141, %107, %122, %82
  %161 = tail call i64 @__temen_op__fs__replace(i64 noundef 0, i64 noundef %1, i64 noundef %1, i64 noundef %3) #5
  ret i64 %161
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

declare i64 @__temen_op__fs__open(i64 noundef, i64 noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__write(i64 noundef, i64 noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__read(i64 noundef, i64 noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__rename(i64 noundef, i64 noundef, i64 noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__remove(i64 noundef, i64 noundef) local_unnamed_addr #2

declare i64 @__temen_op__fs__replace(i64 noundef, i64 noundef, i64 noundef, i64 noundef) local_unnamed_addr #2

; Function Attrs: nofree nounwind
declare noundef i32 @puts(ptr nocapture noundef readonly) local_unnamed_addr #3

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #4

attributes #0 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nofree nounwind }
attributes #4 = { nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #5 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.ident = !{!4}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{!"Ubuntu clang version 18.1.3 (1ubuntu1)"}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!7, !7, i64 0}
!10 = distinct !{!10, !11, !12, !13}
!11 = !{!"llvm.loop.mustprogress"}
!12 = !{!"llvm.loop.isvectorized", i32 1}
!13 = !{!"llvm.loop.unroll.runtime.disable"}
!14 = distinct !{!14, !11, !12, !13}
!15 = distinct !{!15, !16}
!16 = !{!"llvm.loop.unroll.disable"}
!17 = distinct !{!17, !11, !12}
!18 = distinct !{!18, !11, !12, !13}
!19 = distinct !{!19, !11, !12, !13}
!20 = distinct !{!20, !16}
!21 = distinct !{!21, !11, !12}
